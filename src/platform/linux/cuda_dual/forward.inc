// These APIs use resources belonging to the current CUDA stack.
#define FORWARD(name, ...) \
    using Function = decltype(&name); \
    static const Function functions[] = {find<Function>(0, #name), find<Function>(1, #name)}; \
    return functions[current_stack](__VA_ARGS__)

cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) {
    FORWARD(cublasCreate_v2, handle);
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
    FORWARD(cublasDestroy_v2, handle);
}

cublasStatus_t cublasGemmEx(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const void* alpha,
    const void* A,
    cudaDataType Atype,
    int lda,
    const void* B,
    cudaDataType Btype,
    int ldb,
    const void* beta,
    void* C,
    cudaDataType Ctype,
    int ldc,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo) {
    using Function = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType, int, const void*, cudaDataType, int, const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t);
    static const Function functions[] = {find<Function>(0, "cublasGemmEx"), find<Function>(1, "cublasGemmEx")};
    return functions[current_stack](handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
}

cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const void* alpha,
    const void* A,
    cudaDataType Atype,
    int lda,
    long long int strideA,
    const void* B,
    cudaDataType Btype,
    int ldb,
    long long int strideB,
    const void* beta,
    void* C,
    cudaDataType Ctype,
    int ldc,
    long long int strideC,
    int batchCount,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo) {
    using Function = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType, int, long long int, const void*, cudaDataType, int, long long int, const void*, void*, cudaDataType, int, long long int, int, cublasComputeType_t, cublasGemmAlgo_t);
    static const Function functions[] = {find<Function>(0, "cublasGemmStridedBatchedEx"), find<Function>(1, "cublasGemmStridedBatchedEx")};
    return functions[current_stack](handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC, batchCount, computeType, algo);
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
    FORWARD(cublasLtCreate, lightHandle);
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    FORWARD(cublasLtDestroy, lightHandle);
}

cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t computeDesc,
    const void* alpha,
    const void* A,
    cublasLtMatrixLayout_t Adesc,
    const void* B,
    cublasLtMatrixLayout_t Bdesc,
    const void* beta,
    const void* C,
    cublasLtMatrixLayout_t Cdesc,
    void* D,
    cublasLtMatrixLayout_t Ddesc,
    const cublasLtMatmulAlgo_t* algo,
    void* workspace,
    size_t workspaceSizeInBytes,
    cudaStream_t stream) {
    FORWARD(cublasLtMatmul, lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream);
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t operationDesc,
    cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc,
    cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t preference,
    int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
    int* returnAlgoCount) {
    FORWARD(cublasLtMatmulAlgoGetHeuristic, lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, preference, requestedAlgoCount, heuristicResultsArray, returnAlgoCount);
}

cublasStatus_t cublasLtMatmulDescCreate(
    cublasLtMatmulDesc_t* matmulDesc,
    cublasComputeType_t computeType,
    cudaDataType_t scaleType) {
    FORWARD(cublasLtMatmulDescCreate, matmulDesc, computeType, scaleType);
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    FORWARD(cublasLtMatmulDescDestroy, matmulDesc);
}

cublasStatus_t cublasLtMatmulDescSetAttribute(
    cublasLtMatmulDesc_t matmulDesc,
    cublasLtMatmulDescAttributes_t attr,
    const void* buf,
    size_t sizeInBytes) {
    FORWARD(cublasLtMatmulDescSetAttribute, matmulDesc, attr, buf, sizeInBytes);
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* pref) {
    FORWARD(cublasLtMatmulPreferenceCreate, pref);
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    FORWARD(cublasLtMatmulPreferenceDestroy, pref);
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(
    cublasLtMatmulPreference_t pref,
    cublasLtMatmulPreferenceAttributes_t attr,
    const void* buf,
    size_t sizeInBytes) {
    FORWARD(cublasLtMatmulPreferenceSetAttribute, pref, attr, buf, sizeInBytes);
}

cublasStatus_t cublasLtMatrixLayoutCreate(
    cublasLtMatrixLayout_t* matLayout,
    cudaDataType type,
    uint64_t rows,
    uint64_t cols,
    int64_t ld) {
    FORWARD(cublasLtMatrixLayoutCreate, matLayout, type, rows, cols, ld);
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    FORWARD(cublasLtMatrixLayoutDestroy, matLayout);
}

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    FORWARD(cublasSetMathMode, handle, mode);
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId) {
    FORWARD(cublasSetStream_v2, handle, streamId);
}

cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void* workspace, size_t workspaceSizeInBytes) {
    FORWARD(cublasSetWorkspace_v2, handle, workspace, workspaceSizeInBytes);
}

cublasStatus_t cublasSgemm_v2(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const float* alpha,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    const float* beta,
    float* C,
    int ldc) {
    FORWARD(cublasSgemm_v2, handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

cudaError_t cudaDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
    FORWARD(cudaDeviceGetStreamPriorityRange, leastPriority, greatestPriority);
}

cudaError_t cudaDeviceSynchronize(void) {
    FORWARD(cudaDeviceSynchronize);
}

cudaError_t cudaDriverGetVersion(int *driverVersion) {
    FORWARD(cudaDriverGetVersion, driverVersion);
}

cudaError_t cudaEventCreate(cudaEvent_t *event) {
    const auto result = active<decltype(&cudaEventCreate)>("cudaEventCreate")(event);
    if (result == cudaSuccess) track_event(*event);
    return result;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned int flags) {
    const auto result = active<decltype(&cudaEventCreateWithFlags)>("cudaEventCreateWithFlags")(event, flags);
    if (result == cudaSuccess) track_event(*event);
    return result;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    const int owner = event_stack(event);
    auto& state = events();
    const std::lock_guard lock(state.mutex);
    const auto result = find<decltype(&cudaEventDestroy)>(owner, "cudaEventDestroy")(event);
    if (result == cudaSuccess) state.owners.erase(event);
    return result;
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end) {
    FORWARD(cudaEventElapsedTime, ms, start, end);
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
    return find<decltype(&cudaEventQuery)>(event_stack(event), "cudaEventQuery")(event);
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    FORWARD(cudaEventRecord, event, stream);
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return find<decltype(&cudaEventSynchronize)>(event_stack(event), "cudaEventSynchronize")(event);
}

cudaError_t cudaFree(void *devPtr) {
    FORWARD(cudaFree, devPtr);
}

cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes *attr, const void *func) {
    FORWARD(cudaFuncGetAttributes, attr, func);
}

cudaError_t cudaFuncGetName(const char **name, const void *func) {
    FORWARD(cudaFuncGetName, name, func);
}

cudaError_t cudaFuncSetAttribute(const void *func, enum cudaFuncAttribute attr, int value) {
    FORWARD(cudaFuncSetAttribute, func, attr, value);
}

const char* cudaGetErrorString(cudaError_t error) {
    FORWARD(cudaGetErrorString, error);
}

cudaError_t cudaGetLastError(void) {
    FORWARD(cudaGetLastError);
}

cudaError_t cudaGetSymbolAddress(void **devPtr, const void *symbol) {
    FORWARD(cudaGetSymbolAddress, devPtr, symbol);
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    FORWARD(cudaGraphDestroy, graph);
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
    FORWARD(cudaGraphExecDestroy, graphExec);
}

cudaError_t cudaGraphGetEdges_v2(
    cudaGraph_t graph,
    cudaGraphNode_t *from,
    cudaGraphNode_t *to,
    cudaGraphEdgeData *edgeData,
    size_t *numEdges) {
    FORWARD(cudaGraphGetEdges_v2, graph, from, to, edgeData, numEdges);
}

cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *numNodes) {
    FORWARD(cudaGraphGetNodes, graph, nodes, numNodes);
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
    FORWARD(cudaGraphInstantiate, pGraphExec, graph, flags);
}

cudaError_t cudaGraphKernelNodeGetAttribute(
    cudaGraphNode_t hNode,
    cudaKernelNodeAttrID attr,
    cudaKernelNodeAttrValue *value_out) {
    FORWARD(cudaGraphKernelNodeGetAttribute, hNode, attr, value_out);
}

cudaError_t cudaGraphKernelNodeGetParams(cudaGraphNode_t node, struct cudaKernelNodeParams *pNodeParams) {
    FORWARD(cudaGraphKernelNodeGetParams, node, pNodeParams);
}

cudaError_t cudaGraphKernelNodeSetAttribute(
    cudaGraphNode_t hNode,
    cudaKernelNodeAttrID attr,
    const cudaKernelNodeAttrValue *value) {
    FORWARD(cudaGraphKernelNodeSetAttribute, hNode, attr, value);
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    FORWARD(cudaGraphLaunch, graphExec, stream);
}

cudaError_t cudaGraphNodeGetDependencies_v2(
    cudaGraphNode_t node,
    cudaGraphNode_t *pDependencies,
    cudaGraphEdgeData *edgeData,
    size_t *pNumDependencies) {
    FORWARD(cudaGraphNodeGetDependencies_v2, node, pDependencies, edgeData, pNumDependencies);
}

cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType *pType) {
    FORWARD(cudaGraphNodeGetType, node, pType);
}

cudaError_t cudaGraphUpload(cudaGraphExec_t graphExec, cudaStream_t stream) {
    FORWARD(cudaGraphUpload, graphExec, stream);
}

cudaError_t cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags) {
    FORWARD(cudaHostGetDevicePointer, pDevice, pHost, flags);
}

cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void *userData) {
    FORWARD(cudaLaunchHostFunc, stream, fn, userData);
}

cudaError_t cudaLaunchKernel(
    const void *func,
    dim3 gridDim,
    dim3 blockDim,
    void **args,
    size_t sharedMem,
    cudaStream_t stream) {
    FORWARD(cudaLaunchKernel, func, gridDim, blockDim, args, sharedMem, stream);
}

cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t *config, const void *func, void **args) {
    FORWARD(cudaLaunchKernelExC, config, func, args);
}

cudaError_t cudaMalloc(void **devPtr, size_t size) {
    FORWARD(cudaMalloc, devPtr, size);
}

cudaError_t cudaMemGetInfo(size_t *free, size_t *total) {
    FORWARD(cudaMemGetInfo, free, total);
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, enum cudaMemcpyKind kind) {
    FORWARD(cudaMemcpy, dst, src, count, kind);
}

cudaError_t cudaMemcpy2DAsync(
    void *dst,
    size_t dpitch,
    const void *src,
    size_t spitch,
    size_t width,
    size_t height,
    enum cudaMemcpyKind kind,
    cudaStream_t stream) {
    FORWARD(cudaMemcpy2DAsync, dst, dpitch, src, spitch, width, height, kind, stream);
}

cudaError_t cudaMemcpyAsync(
    void *dst,
    const void *src,
    size_t count,
    enum cudaMemcpyKind kind,
    cudaStream_t stream) {
    FORWARD(cudaMemcpyAsync, dst, src, count, kind, stream);
}

cudaError_t cudaMemcpyFromSymbol(
    void *dst,
    const void *symbol,
    size_t count,
    size_t offset ,
    enum cudaMemcpyKind kind) {
    FORWARD(cudaMemcpyFromSymbol, dst, symbol, count, offset, kind);
}

cudaError_t cudaMemset(void *devPtr, int value, size_t count) {
    FORWARD(cudaMemset, devPtr, value, count);
}

cudaError_t cudaMemsetAsync(void *devPtr, int value, size_t count, cudaStream_t stream) {
    FORWARD(cudaMemsetAsync, devPtr, value, count, stream);
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks,
    const void *func,
    int blockSize,
    size_t dynamicSMemSize) {
    FORWARD(cudaOccupancyMaxActiveBlocksPerMultiprocessor, numBlocks, func, blockSize, dynamicSMemSize);
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks,
    const void *func,
    int blockSize,
    size_t dynamicSMemSize,
    unsigned int flags) {
    FORWARD(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, numBlocks, func, blockSize, dynamicSMemSize, flags);
}

cudaError_t cudaOccupancyMaxActiveClusters(
    int *numClusters,
    const void *func,
    const cudaLaunchConfig_t *launchConfig) {
    FORWARD(cudaOccupancyMaxActiveClusters, numClusters, func, launchConfig);
}

cudaError_t cudaPeekAtLastError(void) {
    FORWARD(cudaPeekAtLastError);
}

cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *attributes, const void *ptr) {
    FORWARD(cudaPointerGetAttributes, attributes, ptr);
}

cudaError_t cudaRuntimeGetVersion(int *runtimeVersion) {
    FORWARD(cudaRuntimeGetVersion, runtimeVersion);
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode) {
    FORWARD(cudaStreamBeginCapture, stream, mode);
}

cudaError_t cudaStreamCreate(cudaStream_t *pStream) {
    FORWARD(cudaStreamCreate, pStream);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *pStream, unsigned int flags) {
    FORWARD(cudaStreamCreateWithFlags, pStream, flags);
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t *pStream, unsigned int flags, int priority) {
    FORWARD(cudaStreamCreateWithPriority, pStream, flags, priority);
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    FORWARD(cudaStreamDestroy, stream);
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *pGraph) {
    FORWARD(cudaStreamEndCapture, stream, pGraph);
}

cudaError_t cudaStreamGetCaptureInfo_v3(
    cudaStream_t stream,
    enum cudaStreamCaptureStatus *captureStatus_out,
    unsigned long long *id_out ,
    cudaGraph_t *graph_out ,
    const cudaGraphNode_t **dependencies_out ,
    const cudaGraphEdgeData **edgeData_out ,
    size_t *numDependencies_out) {
    FORWARD(cudaStreamGetCaptureInfo_v3, stream, captureStatus_out, id_out, graph_out, dependencies_out, edgeData_out, numDependencies_out);
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus *pCaptureStatus) {
    FORWARD(cudaStreamIsCapturing, stream, pCaptureStatus);
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
    FORWARD(cudaStreamQuery, stream);
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    FORWARD(cudaStreamSynchronize, stream);
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
    const int owner = event_stack(event);
    if (owner == current_stack)
        return active<decltype(&cudaStreamWaitEvent)>("cudaStreamWaitEvent")(stream, event, flags);
    if (flags != 0) return cudaErrorInvalidValue;
    // The other driver's event cannot enter this stream. Finish the source work
    // on the host before the caller queues the dependent transfer.
    cudaStreamCaptureStatus capture{};
    const auto result = cudaStreamIsCapturing(stream, &capture);
    if (result != cudaSuccess) return result;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    return find<decltype(&cudaEventSynchronize)>(owner, "cudaEventSynchronize")(event);
}

cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags) {
    FORWARD(cudaEventRecordWithFlags, event, stream, flags);
}

cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, cudaGraph_t childGraph) {
    FORWARD(cudaGraphAddChildGraphNode, pGraphNode, graph, pDependencies, numDependencies, childGraph);
}

cudaError_t cudaGraphAddNode(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, size_t numDependencies, struct cudaGraphNodeParams *nodeParams) {
    FORWARD(cudaGraphAddNode, pGraphNode, graph, pDependencies, numDependencies, nodeParams);
}

cudaError_t cudaGraphAddNode_v2(cudaGraphNode_t *pGraphNode, cudaGraph_t graph, const cudaGraphNode_t *pDependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, struct cudaGraphNodeParams *nodeParams) {
    FORWARD(cudaGraphAddNode_v2, pGraphNode, graph, pDependencies, dependencyData, numDependencies, nodeParams);
}

cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle *pHandle_out, cudaGraph_t graph, unsigned int defaultLaunchValue, unsigned int flags) {
    FORWARD(cudaGraphConditionalHandleCreate, pHandle_out, graph, defaultLaunchValue, flags);
}

cudaError_t cudaGraphCreate(cudaGraph_t *pGraph, unsigned int flags) {
    FORWARD(cudaGraphCreate, pGraph, flags);
}

cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph, cudaGraphExecUpdateResultInfo *resultInfo) {
    FORWARD(cudaGraphExecUpdate, hGraphExec, hGraph, resultInfo);
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *pGraphExec, cudaGraph_t graph, unsigned long long flags) {
    FORWARD(cudaGraphInstantiateWithFlags, pGraphExec, graph, flags);
}

cudaError_t cudaLaunchCooperativeKernel(const void *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, cudaStream_t stream) {
    FORWARD(cudaLaunchCooperativeKernel, func, gridDim, blockDim, args, sharedMem, stream);
}

cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
    FORWARD(cudaMemcpy2D, dst, dpitch, src, spitch, width, height, kind);
}

cudaError_t cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count, size_t offset, enum cudaMemcpyKind kind) {
    FORWARD(cudaMemcpyToSymbol, symbol, src, count, offset, kind);
}

cudaError_t cudaMemset2DAsync(void *devPtr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
    FORWARD(cudaMemset2DAsync, devPtr, pitch, value, width, height, stream);
}

cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies, const cudaGraphEdgeData *dependencyData, size_t numDependencies, enum cudaStreamCaptureMode mode) {
    FORWARD(cudaStreamBeginCaptureToGraph, stream, graph, dependencies, dependencyData, numDependencies, mode);
}

cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc,
                                     cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc,
                                     cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo,
                                     cublasLtMatmulHeuristicResult_t* result) {
    FORWARD(cublasLtMatmulAlgoCheck, lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc, algo, result);
}

cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr, void* buf, size_t sizeInBytes, size_t* sizeWritten) {
    FORWARD(cublasLtMatmulAlgoConfigGetAttribute, algo, attr, buf, sizeInBytes, sizeWritten);
}

#undef FORWARD
