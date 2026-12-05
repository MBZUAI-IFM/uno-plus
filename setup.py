import os

from setuptools import setup

from torch.utils.cpp_extension import BuildExtension, CUDAExtension

PATH = os.path.dirname(os.path.abspath(__file__))

CSRCS = [
    os.path.join(PATH, "xllm/csrc/blas.cc"),
    os.path.join(PATH, "xllm/csrc/xllm_extension.cc"),
    os.path.join(PATH, "xllm/csrc/ops/attention.cc"),
    os.path.join(PATH, "xllm/csrc/ops/attention_kernel.cu"),
    os.path.join(PATH, "xllm/csrc/ops/multiseg_attention_kernel.cu"),
    os.path.join(PATH, "xllm/csrc/ops/group_layer_norm.cc"),
    os.path.join(PATH, "xllm/csrc/ops/group_layer_norm_kernel.cu"),
    os.path.join(PATH, "xllm/csrc/ops/group_rms_norm.cc"),
    os.path.join(PATH, "xllm/csrc/ops/group_rms_norm_kernel.cu"),
    os.path.join(PATH, "xllm/csrc/ops/sequence_norm.cc"),
    os.path.join(PATH, "xllm/csrc/ops/sequence_norm_kernel.cu"),
    os.path.join(PATH, "xllm/csrc/ops/timestep_norm.cc"),
    os.path.join(PATH, "xllm/csrc/ops/timestep_norm_kernel.cu"),
    os.path.join(PATH, "xllm/csrc/ops/timestep_decay_norm_kernel.cu"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/extensions/gemm.cpp"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common.cpp"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/util.cpp"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common/util/cuda_runtime.cpp"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common/util/cuda_driver.cpp"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common/transformer_engine.cpp"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common/gemm/cublaslt_gemm.cu"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common/util/multi_stream.cpp"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common/swizzle/swizzle.cu"),
    os.path.join(PATH, "xllm/csrc/transformer_engine/common/common.cu")
]

INCLUDE_DIRS = [
    os.path.join(PATH, "xllm/csrc"),
    os.path.join(PATH, "xllm/csrc/transformer_engine"),
]

CXX_FLAGS = [
    "-O3",
    "-std=c++17",
]

NVCC_FLAGS = [
    # "-rdc=true",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    # "--use_fast_math",
    "--threads",
    "4",
]


def main():
    setup(
        name='xllm',
        version="0.0.1",
        ext_modules=[
            CUDAExtension("xllm_extension",
                          CSRCS,
                          include_dirs=INCLUDE_DIRS,
                          extra_compile_args={
                              "cxx": CXX_FLAGS,
                              "nvcc": CXX_FLAGS + NVCC_FLAGS,
                          })
        ],
        cmdclass={'build_ext': BuildExtension},
    )


if __name__ == "__main__":
    main()
