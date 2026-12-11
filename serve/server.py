"""OpenAI, Anthropic and Responses endpoints over engines that map token ids to tokens, one model loaded at a time.

    basalt serve --model FILE.basalt [--alias NAME] [--host H] [--port P] [--gpu 0,1] [--api-key KEY] ...
    python -m serve.server --model FILE.basalt --engine-bin bin/basalt ...
    python -m serve.server --config config.json          (each entry of its "models" is one model)
    python -m serve.server --mock-engine --port 8080

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel)` -> token ids. ProcessEngine keeps
one `basalt --serve` process resident; MockEngine is a scripted stand-in for tests. Prompts that do not fit the
context are rejected with a 400, never truncated.
"""
from __future__ import annotations

import faulthandler
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

if sys.version_info < (3, 10):    # (Lapilli) 3.10 and newer, as Lapilli has always run (Ubuntu 22.04's)
    print("[server] error: Python 3.10 or newer is required", file=sys.stderr)
    raise SystemExit(2)

faulthandler.enable()   # a segfault leaves a Python traceback on stderr, before the serve imports can crash too

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also runnable as a script
from serve import ROOT, service  # noqa: E402
from serve.config import (build_parser, catalog_settings, check_engine_flags,  # noqa: E402
                          engine_flags_of, grammar_words, model_line, model_settings, more_samplers_on,
                          sampling_defaults_from_config, sampling_items, shared_line, slots_text,
                          start_items, with_spec)
from serve.engine import process as engine_process  # noqa: E402
from serve.engine import suspend  # noqa: E402
from serve.engine.errors import EngineStartError  # noqa: E402
from serve.engine.image_source import image_sources_of  # noqa: E402
from serve.engine.flags import flag_value  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.vision import (EngineVision, Vision, check_gpu, child_env, engine_args, flag_refused, gpu_card_name,  # noqa: E402
                                 VIDEO_MAX_TOKENS, gpu_text, gpus_in_play, model_plan, vision_card, vision_env, vision_item)
from serve.models import dialect_for  # noqa: E402
from serve.handler import Server, serve  # noqa: E402
from serve.security import (LOOPBACK_NAMES, allowed_hosts_of, api_key_from_file, api_key_of,  # noqa: E402
                            exposed_without_key, lan_addresses, origins_of)
from serve.router import Router  # noqa: E402
from serve.startup import Registry, Shared  # noqa: E402
from serve.service import Service, meminfo_mib  # noqa: E402
from serve.engine.progress import load_progress                             # noqa: E402
from serve.util.logbuf import ColorStream, LogBuffer, TeeStream, tail_file  # noqa: E402
from serve.util.loglevel import ERR, WARN, LevelReader                     # noqa: E402
from serve.util.console import LEGEND, tagged  # noqa: E402
from serve.util.lazy import Lazy  # noqa: E402
from serve.util.parallel import parallel_map  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


SWAP_START_TRIES = 2      # a swap's load: a second try for VRAM still being released, not a third for clients to wait on


class ModelError(Exception):
    """One model's checks failed: the server goes on without it, and says why."""


def fail(msg: str) -> None:
    """Print a startup error and exit with status 2."""
    print(f"[server] error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def warn_tight_ram(arena_mib) -> None:
    """Warn at start when less than ~6 GB of RAM is left beside the expert arena (INFO arena_mib)."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(tagged("warning", f"low RAM: {left:.1f} of {total / 2**30:.0f} GB left after experts"), flush=True)


def grammar_entry(on: bool, cli: list[str], used: list[str]) -> tuple[bool, str] | None:
    """(on, origin) for the startup line when the command line or the config file set grammar; None for the default."""
    names = ("--grammar", "--no-grammar")
    origin = "cli" if any(w in names for w in cli) else "config" if any(w in names for w in used) else ""
    return (on, origin) if origin else None


def url_host(host: str) -> str:
    """Format a bind host for an http:// URL: map wildcard addresses to loopback and bracket IPv6 literals."""
    here = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    if ":" in here and not (here.startswith("[") and here.endswith("]")):
        return f"[{here}]"
    return here


def open_when_ready(svc, url, now=False, opener=None):
    """Open the page once, after the first weights load; at once when no load is under way (mock, lazy)."""
    if opener is None:
        import webbrowser
        opener = webbrowser.open
    if now:
        opener(url)
        return
    done, previous = [], svc.on_loaded

    def loaded():
        if previous is not None:
            previous()
        if not done:
            done.append(1)
            opener(url)
    svc.on_loaded = loaded


def model_file_problems(settings) -> list[str]:
    """One plain line for each configured model whose file is missing, a directory or unreadable (the same paths the
    engine is given: relative ones are already resolved against the config file)."""
    out = []
    for i, (m, *_rest) in enumerate(settings):
        if not m.model or not m.engine_bin or (m.mock_engine and m.config):
            continue
        if m.config:
            who = f"model '{m.alias}'" if m.alias else f"models[{i}]"
            where = f' (the "model" key in {Path(m.config).name})'
        else:
            who, where = "model", " (--model)"
        if os.path.isdir(m.model):
            why = f"{m.model} is a directory, not a model file"
        elif not os.path.exists(m.model):
            why = f"file not found: {m.model}"
        else:
            try:
                with open(m.model, "rb"):
                    continue
            except OSError as e:
                why = f"can't read {m.model}: {e.strerror or e}"
        out.append(f"{who}: {why}{where}")
    return out


def pool_plans(engine_bin, model, gpu, words) -> list[dict]:
    """Resolve each replica as a single-GPU engine, including CUDA visibility and model flag validation."""
    requested = gpu_text(gpu)
    if requested == "all":
        first = model_plan(engine_bin, model, "0", words)
        count = first.get("visible_count", 0)
        if count < 2:
            raise ValueError("gpu-mode pool: gpu all needs two or more visible GPUs")
        plans = [first] + [model_plan(engine_bin, model, str(i), words) for i in range(1, count)]
    else:
        plans = [model_plan(engine_bin, model, card.strip(), words) for card in requested.split(",")]
    cards = [plan["cards"][0] for plan in plans]
    identities = [card["smi"] if card["smi"] >= 0 else card["token"] for card in cards]
    if len(set(identities)) != len(cards):
        raise ValueError("gpu-mode pool: GPU selections must refer to distinct physical GPUs")
    return plans


def replica_configs(cfg: dict) -> list[dict]:
    """Give each replica its own CUDA view, engine log and disk conversation cache."""
    if "pool_plans" not in cfg:
        return [cfg]
    replicas = []
    for plan in cfg["pool_plans"]:
        card = plan["cards"][0]
        suffix = f"gpu-{card['smi'] if card['smi'] >= 0 else card['visible']}"
        log = Path(cfg["log"])
        args = cfg["args"] + ["--gpu", "0"]
        where = flag_value(args, "--conversation-cache-dir")
        if where:
            args += ["--conversation-cache-dir", str(Path(where) / suffix)]
        replicas.append({**cfg, "gpu": plan["devices"], "gpu_smi": [card["smi"]], "args": args,
                         "log": str(log.with_stem(f"{log.stem}-{suffix}")),
                         "start_lines": plan.get("notes") or [],
                         "items": [*cfg["items"], f"pool replica {suffix}"]})
    return replicas


def pack_model(a) -> bool:
    """Whether the model is a pack the engine loads (the scripted engine of a config file reads no model files)."""
    return bool(a.model) and not (a.mock_engine and a.config)


def check_settings(a, file_engine: list[str], cli_engine: list[str]) -> None:
    """What one configured model's settings alone say, with no engine and no file read; fail() for what stops the start."""
    try:
        check_gpu(a.gpu, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        fail(str(e))
    pool = gpu_text(a.gpu_mode) == "pool"
    if pool and a.mock_engine:
        fail("gpu-mode pool needs the engine, not --mock-engine")
    if not a.mock_engine and not (a.model and a.engine_bin):
        fail("the server needs --model and the engine binary: run it as basalt serve --config FILE (or --mock-engine)")
    if (file_engine or cli_engine) and not a.model:
        fail("engine flags need --model")
    if pack_model(a):
        if not a.engine_bin:
            fail("--model needs --engine-bin BINARY")
        try:                                            # no engine to ask yet: the words that are never engine flags
            check_engine_flags(file_engine, None, f"--config {a.config}")
            check_engine_flags(cli_engine, None, "command line")
        except ValueError as e:
            fail(str(e))


def plan_of(a, file_engine: list[str], cli_engine: list[str]):
    """The engine's gpu plan for a model (see model_plan), or the ValueError it gave; None for a model with no engine to
    ask. It runs the engine, so the models' plans are asked for at once."""
    if not pack_model(a) or a.mock_engine:
        return None
    try:
        if gpu_text(a.gpu_mode) == "pool":
            return pool_plans(a.engine_bin, a.model, a.gpu, file_engine + cli_engine)
        return model_plan(a.engine_bin, a.model, a.gpu, file_engine + cli_engine, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        return e


def page_settings_for(a, file_engine: list[str], cli_engine: list[str]) -> tuple:
    """(Lapilli) The context and image input this model starts with (serve/engine/settings.py): the command line or
    --config first, then what the server's page kept for this model file, then the defaults. A context it picks is added
    to `cli_engine`, so the engine's plan (plan_of) sees it. (The --vision mode, what the page needs to show and change)
    for check_model; (a.vision, None) for a file it cannot read."""
    from serve.engine import modelfile
    from serve.engine import settings as page
    try:
        mf = modelfile.ModelFile(a.model)
        meta = json.loads(mf.read("meta"))
    except Exception:                                    # an unreadable file: model_config says what is wrong with it
        return a.vision, None
    store = modelfile.cache_dir(mf) / page.FILE
    saved = page.load(store)
    native = page.native_context(meta)
    has_projector = "vision/mmproj" in mf.sections
    if page.flag_given(file_engine + cli_engine, "--max-context"):
        context_source = "command line"
    elif not a.kv_pool and (a.max_running or 0) > 1:    # slots of their own, each with the whole context's cache
        context_source = "slots"
    else:
        want = saved.get("max_context")
        if want:
            try:
                n = page.check_context(want, native)
                context_source = "page"
            except ValueError:
                n, context_source = page.default_context(native), "default"
        else:
            n, context_source = page.default_context(native), "default"
        cli_engine += ["--max-context", str(n)]
    mode = a.vision
    if mode is None:
        want = saved.get("vision")
        mode = "dynamic" if has_projector and want != "off" else "off"
        vision_source = "page" if want else "default"
    else:
        vision_source = "command line"
    return mode, {"path": str(store), "native_context": native, "context_source": context_source,
                  "vision_source": vision_source, "vision_available": has_projector}


def check_model(a, file_engine: list[str], cli_engine: list[str], used_argv: list[str], known, plan, page=None) -> dict:
    """What one configured model's file and flags imply, by the engine's own rules and without loading anything: its
    `plan` (plan_of) is the engine's answer, `page` (Lapilli) its page settings (page_settings_for). ModelError for what
    keeps the model from starting."""
    cfg = {}                                            # what the model file implies
    lines = cfg["start_lines"] = []                     # printed with the model's other lines once all are checked
    pack = pack_model(a)
    if pack:
        from serve.engine import modelfile
        try:
            check_engine_flags(file_engine, known, f"--config {a.config}")
            check_engine_flags(cli_engine, known, "command line")
        except ValueError as e:
            raise ModelError(str(e)) from None
        mode = a.vision
        if page is not None:                            # (Lapilli) the page's choice where the command line leaves it
            mode, cfg["page_settings"] = page
        spec = modelfile.ModelSpec(a.model, alias=a.alias, gpu=a.gpu,
                                   vision=False if a.mock_engine or mode == "off" else mode,
                                   engine_words=tuple(file_engine + cli_engine))
        try:
            cfg.update(modelfile.model_config(spec, a.engine_bin))
        except (OSError, ValueError, KeyError) as e:
            raise ModelError(f"{a.model}: {e}") from None
        if not a.mock_engine:
            # the engine's own choice and its own flag rules, printed once here; the engine then sees only these cards,
            # main first
            if isinstance(plan, ValueError):
                raise ModelError(f"{a.model}: {plan}")
            if isinstance(plan, list):
                cfg["pool_plans"], plan = plan, plan[0]
            card = vision_card(mode)
            if card is not None:                       # a numbered sidecar card: the engine's sm_120 rule is the
                if gpu_card_name(card) is None:        # engine's; the sidecar is its own build and says whether
                    raise ModelError(f"vision: GPU {card} is not found by nvidia-smi")   # the sidecar checks the card itself
            for note in plan.get("notes") or []:
                lines.append(f"[server] {note}")
            if plan.get("warning"):
                lines.append(f"[server] warning: {plan['warning']}")
            cfg["gpu"] = plan["devices"]
            cfg["preserve_cuda_visibility"] = plan.get("preserve_cuda_visibility", False)
            cfg["spec"] = plan.get("spec")
            cfg["gpu_smi"] = [c.get("smi", -1) for c in plan.get("cards") or []]
            if "pool_plans" not in cfg:
                cfg["args"] += ["--gpu", ",".join(str(i) for i in range(len(plan.get("cards") or [])))]
                for flag, value in (("--gpu-mode", gpu_text(a.gpu_mode)), ("--gpu-share", gpu_text(a.gpu_share))):
                    if value:
                        cfg["args"] += [flag, value]
    for flag in a.skipped:
        lines.append(tagged("engine", f"{flag[2:]} from the top level: this model has no such flag, skipped"))
    cfg["items"] = start_items(file_engine, cli_engine,
                               grammar_entry(a.grammar, sys.argv[1:], used_argv), a.debug) if pack and not a.mock_engine else []
    cfg["items"] = with_spec(cfg["items"], cfg.get("spec"))
    if a.alias and not pack:
        cfg["model_name"] = a.alias
    if not cfg.get("model_name") and a.model:
        cfg["model_name"] = Path(a.model).name
    return cfg


def check_alone(m, used_argv: list[str], file_engine: list[str], cli_engine: list[str], known) -> dict:
    """(Lapilli) The checks of a model outside the config, a pack of the models catalog (serve/models_install.py): what
    check_settings and check_model check, its page settings before the engine's plan as register() does. ModelError for
    what keeps it out, never fail(): the server goes on without it."""
    try:
        check_gpu(m.gpu, m.gpu_mode, m.gpu_share)
    except ValueError as e:
        raise ModelError(str(e)) from None
    page = page_settings_for(m, file_engine, cli_engine)
    return check_model(m, file_engine, cli_engine, used_argv, known, plan_of(m, file_engine, cli_engine), page)


TOKENIZER_NEEDED = ("vocab.json", "merges.txt", "token_type.json")


def tokenizer_of(files: dict):
    """The tokenizer the files describe: the byte one for none."""
    if "vocab.json" not in files:
        return ByteTokenizer()
    import tokenizer as ST
    vocab = json.loads(files["vocab.json"].decode("utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = files["merges.txt"].decode("utf-8").split("\n")
    types = json.loads(files["token_type.json"])
    pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
    return ST.Tokenizer(tokens, merges, types, pre=pre)


def drop_sidecar_vision(cfg: dict) -> None:
    """Only a sidecar encoder holds VRAM before the first request; `dynamic` encodes inside the engine, which the
    request loads first anyway."""
    if not cfg.get("vision") or cfg["vision"].get("mode") == "dynamic":
        return
    print(tagged("warning", "lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on"), flush=True)
    del cfg["vision"]


def engine_echo(engine):
    """The tail callback that repeats the engine log's warnings and errors (and the indented lines of an error's
    report) in the server window once the engine is ready; what it wrote while loading is the load bars' business."""
    level = LevelReader()
    in_err_block = False

    def echo_engine_line(text: str, end_pos: int) -> None:
        nonlocal in_err_block
        lvl = level.read(text)
        if lvl == ERR:
            in_err_block = True
            echo = True
        elif in_err_block and text.startswith(("  ", "\t")) and text.strip():
            echo = True
        else:
            in_err_block = False
            echo = lvl == WARN
        if echo and getattr(engine, "known_ctx", 0) > 0 and not engine.loading and end_pos > getattr(engine, "log_ready_pos", 0):
            out = getattr(sys.stdout, "_stream", sys.stdout)
            out.write(text.rstrip() + "\n")
            out.flush()

    return echo_engine_line


def debug_gap_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's decode-gap warnings on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--gap-warnings" not in known:
        return []
    return [] if any(w == "--gap-warnings" or w.startswith("--gap-warnings=") for w in margs) else ["--gap-warnings"]


def debug_trace_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's flight recorder on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--trace-ring" not in known:
        return []
    return [] if any(w == "--trace-ring" or w.startswith("--trace-ring=") for w in margs) else ["--trace-ring"]


def build_model(a, cfg: dict, logs, multi: bool, known) -> Service:
    """The Service of one checked model, unloaded. With several models a numbered vision sidecar waits for its model's
    turn too."""
    from serve.engine import modelfile
    files = cfg.get("tokenizer")
    if files is None:                                   # the mock engine: a directory, or the byte tokenizer without one
        tdir = Path(a.tokenizer)
        files = {n: (tdir / n).read_bytes() for n in modelfile.TOKENIZER_SECTIONS if (tdir / n).exists()}
    if not a.mock_engine:
        missing = [n for n in TOKENIZER_NEEDED if n not in files]
        if missing:                                     # the tokenizer is built at the first request: a pack without
            raise ModelError(f"tokenizer missing: {', '.join(missing)}" if cfg.get("tokenizer") is not None
                             else f"tokenizer missing: {a.tokenizer}/vocab.json")   # one fails here instead
        tok = Lazy(lambda: tokenizer_of(files))
    else:
        tok = tokenizer_of(files)
    has_grammar = False
    more_samplers, gbnf_grammar = a.more_samplers == "on", a.gbnf_grammar == "on"
    if not a.mock_engine:
        vision = None
        env = child_env(cfg)
        sampling_defaults = {**sampling_defaults_from_config(cfg), **a.sampling_launch}
        if a.lazy and not multi:
            drop_sidecar_vision(cfg)
        shown = [x for x in cfg["items"] if x not in cfg.get("shared_items", ())]
        shown += sampling_items(sampling_defaults) + [x for x in [vision_item(cfg.get("vision"), cfg)] if x]
        print(model_line(cfg["model_name"], cfg.get("name_width", 0), shown), flush=True)
        for line in cfg["start_lines"]:
            print(line, flush=True)
        if cfg.get("vision"):
            mode = cfg["vision"].get("mode")
            if mode == "dynamic":
                vision = EngineVision(cfg["vision"])
            else:
                vision = Vision(cfg["vision"], log=cfg.get("log"), env=vision_env(env, mode), start=not multi)
        if a.lazy and not multi:
            print(tagged("model", "unloaded, the first request loads it"), flush=True)
        has_grammar = known is not None and "--grammar" in known
        if a.grammar and not has_grammar:
            print(tagged("warning", "grammar is on but this engine has no --grammar; requests go without one"), flush=True)
        gwords = grammar_words(known)
        if not more_samplers and more_samplers_on(sampling_defaults):
            raise ModelError("--more-samplers is off: a default that sets " + ", ".join(more_samplers_on(sampling_defaults))
                             + " needs --more-samplers on")
        if more_samplers and (known is None or "--more-samplers" not in known):
            print(tagged("warning", "--more-samplers is on but this engine has no --more-samplers; a request that sets "
                         "one is refused"), flush=True)
            more_samplers = False
        if more_samplers:
            gwords += ["--more-samplers", "on"]
        if gbnf_grammar and not has_grammar:
            print(tagged("warning", "--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400"),
                  flush=True)
        cdir = flag_value(engine_args(cfg), "--conversation-cache-dir")
        cmib = flag_value(engine_args(cfg), "--conversation-cache-disk-mib") or "0"
        if cdir and cmib != "0" and a.debug:
            print(tagged("disk", f"conversations={cdir} disk-mib={cmib}"), flush=True)
        # --debug turns the engine's decode-gap warnings and flight recorder on, unless the model's args carry one
        margs = engine_args(cfg)
        gwarn_words = debug_gap_words(a.debug, known, margs) + debug_trace_words(a.debug, known, margs)
        # always built unloaded: the load itself is the lazy path's, started by the caller instead of by a request
        engine = ProcessEngine(cfg["engine_bin"], margs + gwords + gwarn_words, log=cfg.get("log"), env=env, lazy=True)
        if cfg.get("log"):                              # follow the engine's log file
            print(f"[server] engine log: {cfg['log']}", flush=True)
            echo_engine_line = engine_echo(engine)
            threading.Thread(target=tail_file, args=(logs, cfg["log"], "eng"),
                             kwargs={"on_line": echo_engine_line,
                                     "skip": lambda line: load_progress(line) is not None}, daemon=True).start()
        else:
            ProcessEngine.stderr_sink = lambda line: logs.add("eng", line)
        if isinstance(vision, EngineVision):
            vision.attach(engine)
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."], batch=a.max_running or 0), None, dict(a.sampling_launch)
        has_grammar = True
    # the model's exported template, else the bundled one
    template = files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in files else \
        (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
    dialect = dialect_for(cfg.get("arch"), template, cfg.get("chat_protocol"))
    svc = Service(engine, tok, Lazy(lambda: dialect.template(template)),
                  model_name=cfg.get("model_name", "basalt"), vision=vision,
                  sampling_defaults=sampling_defaults, fit_max_tokens=a.fit_max_tokens, grammar=a.grammar,
                  prefill_assistant=getattr(a, "prefill_assistant", True),
                  grammar_engine=bool(a.mock_engine or has_grammar), dialect=dialect,
                  video_max_tokens=a.video_max_tokens or dialect.video_max_tokens or VIDEO_MAX_TOKENS,
                  more_samplers=more_samplers, gbnf_grammar=gbnf_grammar)
    svc.logs = logs
    svc.page_settings = cfg.get("page_settings")      # (Lapilli) what the page's Engine settings show and change
    svc.idle_unload_s = a.idle_unload or 0
    svc.idle_sleep_s = a.idle_sleep or 0
    svc.min_free_vram_mib = a.min_free_vram_mib or 0
    svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0
    svc.answer_room = a.answer_room
    svc.reasoning_effort = a.reasoning_effort
    svc.thinking_loop_tokens = a.thinking_loop_tokens
    svc.force_call_on_reopen = a.force_call_on_reopen
    svc.gpu_indices = gpus_in_play(cfg, engine_args(cfg) if not a.mock_engine else [])   # the cards /metrics reads
    svc.gpu_index = svc.gpu_indices[0]
    if multi:
        svc.start_tries = SWAP_START_TRIES
    return svc


def check_models(services: list[Service], pools: dict[Service, list[Service]] | None = None) -> None:
    """Refuse aliases that answer for two entries, and one conversation folder shared by two: each model's chats keep
    their own budget. The model file's name is a request route too (docs/configuration/models.md), not an identity:
    several profiles of one file each have their own alias, so only the alias is checked here. ModelError names the
    last of the models given, the one that clashes with those before it."""
    pools = pools or {}
    seen: dict[str, Service] = {}
    folders: dict[str, str] = {}
    for svc in services:
        if seen.setdefault(svc.model, svc) is not svc:
            raise ModelError(f"--config: {svc.model!r} names two models: give each its own alias")
        for replica in pools.get(svc, [svc]):
            args = getattr(replica.engine, "spawn", (None, []))[1]
            where = flag_value(args, "--conversation-cache-dir")
            if where and (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" and \
                    folders.setdefault(where, svc.model) != svc.model:
                raise ModelError(f"--config: {svc.model} and {folders[where]} share the conversation folder {where}: give each its own")


def catalog_models(ap, folder, settings, cfgs, known, refused, config) -> list[tuple]:
    """(Lapilli) The packs of the models catalog that the model folder holds, as (model, settings, cfg) to serve after the
    models the user lists (serve/models_install.py); `cfgs` holds None for a listed model its checks refused. A pack the
    user's config or command line already serves (the same file name and size) is not doubled; one whose names a listed
    model takes, or that cannot run here, is left out with its reason (folder.unavailable): it never stops the start."""
    taken: set[str] = set()
    for (m, *_), cfg in zip(settings, cfgs):
        if not m.model:
            continue
        name, file = (cfg or {}).get("model_name") or m.alias or Path(m.model).name, Path(m.model).name
        k = folder.match(m.model)
        if k:
            folder.configured[k] = name
        taken |= {name, file}
    out = []
    for k in folder.present():
        if k in folder.configured:
            continue
        entry = folder.entry(k)
        clash = {k, Path(entry["model"]).name} & taken
        if clash:
            folder.unavailable[k] = f"a model of this server is already named {sorted(clash)[0]}"
            continue
        short = folder.short_of_cards(k)                # its settings name more cards than this server sees
        if short:
            folder.unavailable[k] = short
            continue
        try:
            st = catalog_settings(ap, sys.argv[1:], entry, config, refused)
            cfg = check_alone(st[0], st[1], st[2], st[3], known)
        except (ModelError, ValueError) as e:
            folder.unavailable[k] = str(e)
            continue
        except SystemExit:                              # argparse refused a value (its message went to stderr)
            folder.unavailable[k] = "its settings were refused"
            continue
        out.append((k, st, cfg))
    return out


RAM_FLOOR_BEAT_MIB = 1024    # kept free above the engines' own RAM reserve while models are parked
RAM_RESERVE_DEFAULT_MIB = 2048


def remove_from_router(router: Router, folder, model: str, totals_owner: dict) -> None:
    """(Lapilli) About > Models' "Remove": the router lets go of a pack of the model folder before its file is deleted
    (ModelsFolder.remove, whose on_removed this is); InstallError says why not, and then the file stays. What add_model gave the
    model goes with it: its totals file is free again for a later download (it stays on the disk and is read back then), and its
    engine's handles close as at shutdown (no engine runs: the router refuses a loaded model)."""
    from serve.models_install import InstallError
    name = folder.served.get(model)
    s = router.service_for(name) if name else None
    if s is None:
        return                                       # not in the list (any more): only the file goes
    why = router.remove(s)
    if why != "removed":
        raise InstallError({
            "loaded": f"{s.model} is the model in service: switch to another model, or unload it, first",
            "busy": f"{s.model} is loading or a request waits for it: try again when it is idle",
            "front": f"{s.model} is the server's first model, which holds the settings the models share",
            "last": f"{s.model} is the server's only model",
        }.get(why, why) + ".")
    if s.totals_path and totals_owner.get(s.totals_path) == s.model:
        del totals_owner[s.totals_path]
    for close in filter(None, [getattr(s.engine, "close", None), s.vision.close if s.vision else None]):
        close()
    print(tagged("models", f"{s.model} removed from the list"), flush=True)


def check_model_cache(a, models: int) -> None:
    """The model cache's setting against the options and the number of models; fail() for one that cannot work."""
    if a.model_cache_mib < 0:
        fail(f"--model-cache-mib {a.model_cache_mib} must be 0 (off) or more")
    if not a.model_cache_mib:
        return
    if models < 2:
        fail("--model-cache-mib parks a model when the router switches to another: it needs two or more models in --config")
    if a.mock_engine:
        fail("--model-cache-mib needs the engine, not --mock-engine")
    if not suspend.available():
        fail("--model-cache-mib needs the driver's process suspend, which is Linux only: it parks a model as an engine "
             "asleep in RAM (idle-sleep uses the same)")


def model_cache_plan(a, services: list[Service]) -> tuple[int, int]:
    """The model cache's budget and RAM floor in MiB, from the options and the models' own `ram-reserve-mib`; (0, 0) when
    off. The floor is the highest reserve of any model and a margin, so the cache ends a parked model before the
    engines' own RAM guard acts. A setting that cannot work stops the start."""
    check_model_cache(a, len(services))
    if not a.model_cache_mib:
        return 0, 0
    reserve = max(int(flag_value(getattr(s.engine, "spawn", (None, []))[1], "--ram-reserve-mib") or RAM_RESERVE_DEFAULT_MIB)
                  for s in services)
    floor, total = reserve + RAM_FLOOR_BEAT_MIB, meminfo_mib("MemTotal")
    if total is not None and a.model_cache_mib > total - floor:
        fail(f"--model-cache-mib {a.model_cache_mib} is more than this machine can park: {total} MiB of RAM, "
             f"{floor} MiB of it kept free (ram-reserve-mib {reserve})")
    print(tagged("parking", f"up to {a.model_cache_mib} MiB of switched-away models, least recently used out first; "
                            f"ends one when RAM available drops under {floor} MiB"), flush=True)
    return a.model_cache_mib, floor


def main() -> int:
    ap = build_parser()
    engine_bin = ap.parse_known_args(sys.argv[1:])[0].engine_bin
    try:                                                # the engine's say on each flag comes with the registration below
        settings = model_settings(ap, sys.argv[1:])
    except ValueError as e:
        fail(f"--config: {e}")
    a = settings[0][0]                                  # the options every model shares read the same in each
    multi = len(settings) > 1
    service.DEBUG, engine_process.REQUEST_LINES = a.debug, a.request_lines
    logs = LogBuffer()                                  # this process's and the engine's output
    sys.stdout, sys.stderr = (TeeStream(ColorStream.wrap(sys.stdout), logs, "srv"),
                              TeeStream(ColorStream.wrap(sys.stderr), logs, "srv"))
    print(tagged("legend", LEGEND), flush=True)          # first line, so the key precedes every value
    problems = model_file_problems(settings)
    for line in problems:
        print(f"[server] error: {line}", file=sys.stderr)
    if problems:
        return 2
    # everything the settings alone can say is checked before the server listens, so a bad start exits at once; what
    # needs the engine is checked after, while the page is already up
    for m, _, file_engine, cli_engine in settings:
        check_settings(m, file_engine, cli_engine)
    aliases = [m[0].alias for m in settings if m[0].alias]
    for alias in aliases:
        if aliases.count(alias) > 1:
            fail(f"--config: {alias!r} names two models: give each its own alias")
    check_model_cache(a, len(settings))
    if (a.image_url_host or a.image_dir) and not a.mock_engine and all(m[0].vision == "off" for m in settings):
        fail("--image-url-host and --image-dir need --vision (image input is off)")
    try:
        image_sources = image_sources_of(a.image_url_host, a.image_dir, a.image_remote_only)
    except ValueError as e:
        fail(str(e))
    shared = Shared(logs)
    shared.image_sources = image_sources
    used_argv = settings[0][1]
    if any(x == "--api-key" and i + 1 < len(used_argv) and not used_argv[i + 1].strip() or x.strip() == "--api-key="
           for i, x in enumerate(used_argv)):
        # an empty key would silently disable authentication
        print("[server] error: --api-key is empty (give a key, or leave it out)", file=sys.stderr)
        return 2
    if a.max_payload_mib < 1:
        fail(f"--max-payload-mib {a.max_payload_mib} must be at least 1")
    shared.max_payload = a.max_payload_mib << 20
    if a.api_key_file:
        if a.api_key:
            print("[server] error: give --api-key or --api-key-file, not both", file=sys.stderr)
            return 2
        try:
            a.api_key = api_key_from_file(a.api_key_file)
        except ValueError as e:
            print(f"[server] error: {e}", file=sys.stderr)
            return 2
    try:
        shared.api_key = api_key_of(a.api_key)
    except ValueError as e:
        print(f"[server] error: {e}: give a key, or leave --api-key out", file=sys.stderr)
        return 2
    try:
        shared.cors_origins = origins_of(a.cors_origin, "--cors-origin", wildcard=True)
        shared.session_headers = tuple(h.strip().lower() for h in (a.session_headers or "").split(",") if h.strip())
        shared.allowed_hosts = allowed_hosts_of(a.allowed_host)
    except (ValueError, SystemExit) as e:
        fail(str(e).removeprefix("[server] error: "))
    try:                                                # fail fast if the port is taken
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError:
        fail(f"port {a.port} is in use (--port N)")
    if shared.allowed_hosts:
        print(tagged("warning", "Host check off, any name is accepted (--allowed-host *)") if "*" in shared.allowed_hosts
              else tagged("hosts", ",".join(shared.allowed_hosts)), flush=True)
    if shared.cors_origins:
        print(tagged("cors", ",".join(shared.cors_origins)), flush=True)
        if "*" in shared.cors_origins and not shared.api_key:
            print(tagged("warning", "any web page can use the model (--api-key KEY)"), flush=True)
    if image_sources.url_hosts or image_sources.dirs or image_sources.remote_only:
        print(tagged("images", f"from other machines{' and this one' if image_sources.remote_only else ''}: "
                               f"url-hosts={','.join(a.image_url_host) or '-'} "
                               f"dirs={','.join(image_sources.dirs) or '-'}"), flush=True)
    registry = Registry([(m.alias or (Path(m.model).name if m.model else "basalt"),
                          Path(m.model).name if m.model else "basalt",
                          int(flag_value(cli_engine, "--max-context") or flag_value(file_engine, "--max-context") or 0))
                         for m, _, file_engine, cli_engine in settings])
    router = Router([], shared=shared, registry=registry)
    router.lenient = not a.config                    # (Lapilli) one model named on the command line: see Router.lenient
    # (Lapilli) the packs of the models catalog the model folder holds (serve/models_install.py), served after the models the
    # user lists, with their measured settings, once those are registered (register()); About > Models downloads the others.
    # Neither an install nor a Remove until then (ModelsFolder.starting): the registration reads the folder.
    from serve.models_install import ModelsFolder
    folder = ModelsFolder(a.models_dir or str(ROOT / "models"), ROOT)
    folder.starting = True
    router.models_folder = folder
    router.images = None
    images_server = getattr(a, "images_server", "") or ""
    if images_server == "off":
        images_server = ""
    elif not images_server:                          # (Lapilli) the sd-server shipped next to basalt: the tab by itself
        images_server = next((str(c) for c in (ROOT / "bin" / "sd-server.exe", ROOT / "bin" / "sd-server") if c.is_file()), "")
    if images_server:                                # (Lapilli, V100) images beside the chat (serve/images.py)
        from serve.images import Images, ImagesConfig
        a.images_server = images_server
        a.images_models = a.images_models or str(ROOT / "models" / "images")   # where the tab's Install puts the models
        router.images = Images(ImagesConfig(server=a.images_server, models=a.images_models, card=a.images_card,
                                            port=a.images_port, cap_gib=a.images_cap_gib,
                                            ffmpeg=getattr(a, "images_ffmpeg", "") or None), router)
        print(tagged("images", f"{a.images_server} on card {a.images_card}, models {a.images_models}"), flush=True)

    def give_cards(s: Service) -> None:
        if router.images is not None:
            s.release_gpu = router.images.release_gpu
    # (Lapilli) About > Page settings, "Keep conversations and images on the server": off until a page turns it on, for every
    # page of this server (serve/page_conversations.py, serve/page_gallery.py); kept in the server's folder, beside the page's
    # engine settings; the images the page makes go into the gallery as their jobs finish
    from serve.engine.modelfile import cache_root
    from serve.page_conversations import PageConversations
    from serve.page_gallery import PageGallery
    router.page_conversations = PageConversations(cache_root() / "lapilli-page")
    router.page_gallery = PageGallery(cache_root() / "lapilli-page", router.page_conversations)
    if router.images is not None:
        router.images.on_completed = router.page_gallery.add_job
    httpd = serve(router, host=a.host, port=a.port)
    here = url_host(a.host)
    # the one place the addresses and the APIs are printed: the server listens before the models are checked
    print(tagged("ready", f"http://{here}:{a.port}/v1  openai+anthropic  stats http://{here}:{a.port}/"
                 + (" api-key=on" if shared.api_key else "")), flush=True)
    if a.host not in LOOPBACK_NAMES:
        # reachable from other devices: print the addresses
        ips = lan_addresses()
        for ip in ips:
            print(tagged("network", f"http://{url_host(ip)}:{a.port}/v1"), flush=True)
        if not ips:
            print(tagged("network", f"port={a.port}"), flush=True)
        if exposed_without_key(a.host, shared.api_key):
            print(tagged("warning", "no api key, open to the network (--api-key KEY)"), flush=True)

    def announcer(s: Service, m):
        first_load, said_video = [True], [False]

        def announce():
            """After every weights load: the slot table once, then the weights line (no URL)."""
            engine = s.engine
            if first_load[0]:
                first_load[0] = False
                if not a.mock_engine:
                    warn_tight_ram(engine.info.get("arena_mib"))
                if getattr(engine, "batch", 0):
                    print(tagged("slots", slots_text(engine.batch, engine.max_context, m.kv_pool) + ", others queue"),
                          flush=True)
            print(tagged("weights", f"loaded{f' {s.model}' if multi else ''}, ctx={engine.max_context} "
                                    f"images={'on' if s.vision else 'off'}"), flush=True)
            # with image input on, whether video works too: the encoder's own word (FFmpeg found or not), once
            video = s.vision.video_state() if s.vision is not None and hasattr(s.vision, "video_state") else None
            if video and not said_video[0]:
                said_video[0] = True
                state, _, why = video.partition(" ")
                print(tagged("video", f"{state}, {why}" if s.dialect.video_pad else "off, this model reads no video"),
                      flush=True)
        return announce

    stopped = threading.Event()
    from serve.totals import totals_path_of, totals_path_for_model, totals_reset_file
    pricing_cli = getattr(a, "pricing_cli", set())
    totals_owner: dict[str, str] = {}               # (Lapilli) here: About > Models adds and removes packs after the start

    def register() -> None:
        """Check each model with the engine and put its Service on the router, in the config's order. A model that fails
        is named and left out; the others serve. (Lapilli) Then the packs of the models catalog the model folder holds."""
        nonlocal multi
        refused = (lambda path, group: flag_refused(engine_bin, path, group)) if engine_bin else None
        try:
            checked = model_settings(ap, sys.argv[1:], refused)
        except ValueError as e:
            return give_up(f"--config: {e}")
        try:
            known = engine_flags_of(engine_bin) if engine_bin else None
        except ValueError as e:
            return give_up(str(e))
        # (Lapilli) the context and image input each model starts with, from the server's page (page_settings_for): before
        # the plans, which see the context it picks
        pages = [page_settings_for(m, file_engine, cli_engine) if pack_model(m) and not m.mock_engine else None
                 for m, _, file_engine, cli_engine in checked]
        plans = parallel_map(lambda m: plan_of(m[0], m[2], m[3]), checked)
        cfgs: list[dict | None] = []
        for i, ((m, used, file_engine, cli_engine), plan) in enumerate(zip(checked, plans)):
            try:
                cfgs.append(check_model(m, file_engine, cli_engine, used, known, plan, pages[i]))
            except ModelError as e:
                cfgs.append(None)
                refuse(i, str(e))
        ok = [i for i, c in enumerate(cfgs) if c is not None]
        if not ok:
            return give_up("no model passed its checks")
        # (Lapilli) the packs of the models catalog the model folder holds, checked once the listed models are and served
        # after them; counted with them, as before the server listened first: several models (their totals files, their
        # names in the lines) and the engine line of what they share
        offered = [] if a.mock_engine else catalog_models(ap, folder, checked, cfgs, known, refused, a.config)
        multi = multi or bool(offered)
        every = [cfgs[i] for i in ok] + [cfg for _, _, cfg in offered]
        width = max(len(c.get("model_name") or "") for c in every) + 1
        shared_items = [x for x in every[0].get("items", []) if all(x in c.get("items", []) for c in every[1:])] \
            if len(every) > 1 else []
        line, shared_sleep = shared_line(shared_items, [checked[i][0].idle_sleep for i in ok]
                                         + [st[0].idle_sleep for _, st, _ in offered])
        if line:
            print(tagged("engine", line), flush=True)

        def built(m, cfg: dict, several: bool) -> tuple:
            """A checked model's Service, its replicas (with --gpu-mode pool the Service then one per other card; else the
            Service alone) and its totals file (None: none kept); ModelError for what keeps it out."""
            configs = replica_configs(cfg)
            replicas = [build_model(m, c, logs, several or len(configs) > 1, known) for c in configs]
            s = replicas[0]
            check_models([*router.services, s], {**router.pools, s: replicas})
            for replica in replicas[1:]:
                replica.share_model_state(s)
            tp = totals_path_of(a.totals_file, a.config)
            if tp and several:
                tp = totals_path_for_model(tp, s.model)
                if tp in totals_owner:
                    raise ModelError(f"models {totals_owner[tp]!r} and {s.model!r} would share the totals file {tp}; "
                                     "rename one of them")
                totals_owner[tp] = s.model
            return s, replicas, tp

        def started(s: Service, replicas: list, m, tp, several: bool) -> None:
            """What a model that passed gets before it serves: its prices and totals, each replica's idle timers and load
            lines."""
            s.cost_input_per_million = a.cost_in
            s.cost_output_per_million = a.cost_out
            s.cost_cache_write_per_million = a.cost_cache_write
            s.cost_cache_hit_per_million = a.cost_cache_hit
            if tp:
                if a.totals_reset:
                    prev = totals_reset_file(tp)
                    if prev:
                        print(tagged("totals", f"reset {s.model}, previous saved to {prev}"), flush=True)
                s.totals_path = tp
                s.load_totals(pricing_cli)
            for replica in replicas:
                replica.start_idle_unload(unloader=lambda idle_for=None, r=replica: router.unload(r, idle_for=idle_for))
                replica.start_idle_sleep(announce=not shared_sleep, name=s.model if several else None)
                replica.on_loaded = announcer(replica, m)
                give_cards(replica)                     # (Lapilli) the Images tab borrows the cards from it

        for i in ok:
            if stopped.is_set():
                return
            m = checked[i][0]
            cfgs[i]["shared_items"], cfgs[i]["name_width"] = shared_items, width
            try:
                s, replicas, tp = built(m, cfgs[i], multi)
            except ModelError as e:
                refuse(i, str(e))
                continue
            started(s, replicas, m, tp, multi)
            router.add_service(s, i, replicas if len(replicas) > 1 else [])
        for k, st, cfg in offered:                      # (Lapilli) the catalog's packs, after the models the user lists
            if stopped.is_set():
                return
            cfg["shared_items"], cfg["name_width"] = shared_items, width
            try:
                s, replicas, tp = built(st[0], cfg, multi)
            except ModelError as e:
                folder.unavailable[k] = str(e)
                continue
            started(s, replicas, st[0], tp, multi)
            router.add(s, replicas if len(replicas) > 1 else ())
            folder.served[k] = s.model

        def add_model(model: str) -> None:
            """(Lapilli) A pack About > Models downloaded joins the router without a restart, checked and built as at
            start; ModelError (its row shows it) when it cannot run here."""
            entry = folder.entry(model)
            try:
                st = catalog_settings(ap, sys.argv[1:], entry, a.config, refused)
            except (ValueError, SystemExit) as e:
                raise ModelError(f"its settings were refused: {e}") from None
            cfg = check_alone(st[0], st[1], st[2], st[3], known)
            names = {n for x in router.services for n in x.served_names()}
            clash = {model, Path(entry["model"]).name} & names
            if clash:
                raise ModelError(f"a model of this server is already named {sorted(clash)[0]}")
            cfg["shared_items"], cfg["name_width"] = [], 0
            s, replicas, tp = built(st[0], cfg, True)
            router.front.start_tries = SWAP_START_TRIES     # a router of one model no longer is
            started(s, replicas, st[0], tp, True)
            router.add(s, replicas if len(replicas) > 1 else ())
            folder.served[model] = s.model
            folder.unavailable.pop(model, None)
            print(tagged("models", f"{s.model} added: {entry['model']}"), flush=True)
        folder.on_installed = add_model
        folder.on_removed = lambda model: remove_from_router(router, folder, model, totals_owner)
        folder.starting = False
        services = list(router.services)
        if not services:
            return give_up("no model passed its checks")
        try:
            if a.model_cache_mib and len(services) > 1:
                router.set_cache(*model_cache_plan(a, services))
        except SystemExit:                              # fail() printed why
            return give_up(None)
        router.start_telemetry()
        if router.cache is not None:
            router.start_guard()
        registry.finish()
        first = registry.slots[0].svc
        if a.mock_engine:
            for s in services:
                s.on_loaded()
        if not a.mock_engine and not a.lazy and first is not None:
            if multi or first in router.pools:
                router.preload(first)                   # the first entry; a failed load leaves the others servable
            else:
                first.start_load()                      # the page and the API are up; requests wait for the load
        if a.open:
            open_when_ready(router.front, f"http://{here}:{a.port}/", now=bool(a.mock_engine or a.lazy))

    def refuse(index: int, why: str) -> None:
        name = registry.slots[index].name
        print(f"[server] error: model '{name}': {why}", file=sys.stderr, flush=True)
        registry.failed(index, why)

    def give_up(why) -> None:
        if why:
            print(f"[server] error: {why}", file=sys.stderr, flush=True)
        registry.abort(why or "start failed")

    def register_guarded() -> None:
        try:
            register()
        except Exception:
            import traceback
            traceback.print_exc()
            give_up("the model checks crashed")

    threading.Thread(target=register_guarded, daemon=True, name="register").start()
    # SIGTERM takes Ctrl+C's path (QUIT to the engine) so a container stop does not orphan it
    def on_sigterm(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one stop: a later TERM must not cut the engine's QUIT short
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass
    rc = 0
    try:
        while True:
            time.sleep(1)                               # a timed wait keeps Ctrl+C deliverable
            first = registry.slots[0].svc
            if registry.fatal is not None:              # the checks of the whole start failed
                rc = 2
                raise KeyboardInterrupt
            if first is not None and first.boot_error is not None:   # the start-up load failed: requests waiting on it get the error
                time.sleep(2)
                rc = 1
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        stopped.set()
        if not rc:
            print("[server] stopping (Ctrl+C again to force)", flush=True)
        services = list(router.services)
        closers = [router.stop, httpd.shutdown, router.images.close if router.images else None, folder.installer.cancel]
        for s in router.engines:
            closers += [getattr(s.engine, "close", None), s.vision.close if s.vision else None]
        for close in filter(None, closers):
            try:
                close()
            except KeyboardInterrupt:                   # second Ctrl+C: do not wait for the engine
                for s in router.engines:
                    if getattr(s.engine, "proc", None):
                        s.engine.proc.kill()
        print("[server] stopped", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
