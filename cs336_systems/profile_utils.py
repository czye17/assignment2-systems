import os
import pdb
import json
import shlex
import torch
import pandas as pd

from statistics import mean
from pathlib import Path
import subprocess


# pandas.DataFrame.to_latex() 
# pandas.DataFrame.to_typst() 

CUDA_KERNEL_SUFFIX = 'cuda_gpu_kern_sum'
NVTX_PROJ_SUFFIX = 'nvtx_gpu_proj_sum'


def get_nsys_files(path='outputs/nsys'):
    path_obj = Path(path)
    nsys_files = list(path_obj.glob('*.nsys-rep'))
    return nsys_files


def nsys_to_csv(nsys_path):
    cmd = f'nsys stats --report {NVTX_PROJ_SUFFIX} --format csv --timeunit msec --output . {nsys_path}'
    subprocess.run(shlex.split(cmd))

    cmd = f'nsys stats --report {CUDA_KERNEL_SUFFIX} --format csv --timeunit msec --output . {nsys_path}'
    subprocess.run(shlex.split(cmd))


def build_tables(path='outputs/nsys'):
    benchmarks = ['forward', 'back', 'optim']
    model_sizes = ['small', 'medium']
    contexts = [128, 256, 512]
    dataframes = {}

    for size in model_sizes:
        for ctx in contexts:
            for bench in benchmarks:
                dataframes[f'{bench}_{size}_ctx{ctx}_{CUDA_KERNEL_SUFFIX}'] = pd.read_csv(f'outputs/nsys/{bench}_{size}_ctx{ctx}_{CUDA_KERNEL_SUFFIX}.csv')

                dataframes[f'{bench}_{size}_ctx{ctx}_{NVTX_PROJ_SUFFIX}'] = pd.read_csv(f'outputs/nsys/{bench}_{size}_ctx{ctx}_{NVTX_PROJ_SUFFIX}.csv')


    # forward_pass_timing(model_sizes, contexts, dataframes, path)
    # most_common_kernel(model_sizes, contexts, dataframes)
    # kernel_pct(model_sizes, contexts, dataframes)
    # softmax_pct(model_sizes, contexts, dataframes)
    # mixed_precision_timing(model_sizes, contexts)
    # peak_memory(contexts)
    # model_compile(benchmarks, model_sizes, contexts)
    attn_kernel()


def forward_pass_timing(model_sizes, contexts, dataframes, path):
    print(f'| Model Size | Context Length | Forward (timeit) | Forward (nsys) |')
    print(f'| :--- | :---: | ---: | ---: |')
    for size in model_sizes:
        for ctx in contexts:
            with open(f'{path}/forward_{size}_ctx{ctx}.json', 'r') as jsonf:
                json_times = json.load(jsonf)['times']
                json_time_avg = mean(json_times)

            df = dataframes[f'forward_{size}_ctx{ctx}_{NVTX_PROJ_SUFFIX}']
            nsys_time_avg = df['Proj Avg (ms)'].loc[df['Range'] == ':forward pass in eval'].item()

            print(f'| {size} | {ctx} | {json_time_avg*1e3:.2f} | {nsys_time_avg:.2f} |')
    print()


def peak_memory(contexts):
    print(f'### Peak Memory in Forward Pass')
    print(f'| Context Length | FP32 (GB) | BF16 (GB) |')
    print(f'| :---: | ---: | ---: |')
    for ctx in contexts:
        def get_time(format):
            with open(f'outputs/memory/forward_med_ctx{ctx}_{format}.json', 'r') as jsonf:
                return json.load(jsonf)['mem']
        fp_32 = get_time('none')
        bf_16 = get_time('bf16')
        print(f'| {ctx} | {fp_32:.2f} | {bf_16:.2f} |')
    print()
    print(f'### Peak Memory in Full Training Step Pass')
    print(f'| Context Length | FP32 (GB) | BF16 (GB) |')
    print(f'| :--- | ---: | ---: |')
    for ctx in contexts:
        def get_time(format):
            with open(f'outputs/memory/optim_med_ctx{ctx}_{format}.json', 'r') as jsonf:
                return json.load(jsonf)['mem']
        fp_32 = get_time('none')
        bf_16 = get_time('bf16')
        print(f'| {ctx} | {fp_32:.2f} | {bf_16:.2f} |')
    print()


def mixed_precision_timing(model_sizes, contexts):
    print(f'### Forward Pass')
    print(f'| Model Size | Context Length | FP32 | FP16 | BF16 |')
    print(f'| :--- | :---: | ---: | ---: | ---: |')
    for size in model_sizes:
        for ctx in contexts:
            def get_time(format):
                with open(f'outputs/precision/forward_{size}_{format}.json', 'r') as jsonf:
                    return mean(json.load(jsonf)['times'])
            fp_32 = get_time('none')
            bf_16 = get_time('bf16')
            fp_16 = get_time('fp16')
            print(f'| {size} | {ctx} | {fp_32:.2f} | {fp_16:.2f} | {bf_16:.2f} |')
    print(f'### Backward Pass')
    print(f'| Model Size | Context Length | FP32 | FP16 | BF16 |')
    print(f'| :--- | :---: | ---: | ---: | ---: |')
    for size in model_sizes:
        for ctx in contexts:
            def get_time(format):
                with open(f'outputs/precision/back_{size}_{format}.json', 'r') as jsonf:
                    return mean(json.load(jsonf)['times'])
            fp_32 = get_time('none')
            bf_16 = get_time('bf16')
            fp_16 = get_time('fp16')
            print(f'| {size} | {ctx} | {fp_32:.2f} | {fp_16:.2f} | {bf_16:.2f} |')


def most_common_kernel(model_sizes, contexts, dataframes):
    print(f'| Size | Context | Forward | For (%) | For (ms) | For(#) |')
    print(f'| :--- | :---: | :--- | ---: | ---: | ---: |')
    for size in model_sizes:
        for ctx in contexts:
            # already sorted by total time
            forward_df = dataframes[f'forward_{size}_ctx{ctx}_{CUDA_KERNEL_SUFFIX}'] 
            forward_kernel = forward_df['Name'].iloc[0]
            forward_pct = forward_df['Time (%)'].iloc[0]
            forward_time = forward_df['Total Time (ms)'].iloc[0]
            forward_num = forward_df['Instances'].iloc[0]

            print(f'| {size} | {ctx} | {forward_kernel} | {forward_pct:.1f} | {forward_time:.2f} | {forward_num:,} |')
    print()
    print('Backwards')
    print()

    print(f'| Size | Context | Backward | Back (%) | Back (ms) | Back (#) |')
    print(f'| :--- | :---: | :--- | ---: | ---: | ---: |')
    for size in model_sizes:
        for ctx in contexts:
            # already sorted by total time
            back_df = dataframes[f'back_{size}_ctx{ctx}_{CUDA_KERNEL_SUFFIX}'] 
            back_kernel = back_df['Name'].iloc[0]
            back_pct = back_df['Time (%)'].iloc[0]
            back_time = back_df['Total Time (ms)'].iloc[0]
            back_num = back_df['Instances'].iloc[0]

            print(f'| {size} | {ctx} | {back_kernel} | {back_pct:.1f} | {back_time:.2f} | {back_num:,} | ')
    print()


def kernel_pct(model_sizes, contexts, dataframes):
    print(f'| Size | Context | Forward (%) | Backward (%) | Optim (%) |')
    print(f'| :--- | :---: | ---: | ---: | ---: |')
    for size in model_sizes:
        for ctx in contexts:
            # already sorted by total time
            def get_mm_pct(dataframes, bench):
                df = dataframes[f'{bench}_{size}_ctx{ctx}_{CUDA_KERNEL_SUFFIX}'] 
                df['is_matmul'] = df['Name'].str.contains(r'gemm|cutlass', case=False)
                mm_pct = df.loc[df['is_matmul']][['Time (%)']].sum().item()
                return mm_pct 

            forward_pct = get_mm_pct(dataframes, 'forward')
            back_pct = get_mm_pct(dataframes, 'back')
            optim_pct = get_mm_pct(dataframes, 'optim')
            print(f'| {size} | {ctx} | {forward_pct:.1f} | {back_pct:.1f} | {optim_pct:.1f} |')
    print()


def softmax_pct(model_sizes, contexts, dataframes):
    print(f'| Model Size | Context Length | Softmax | Matmul (Score) | Matmul (Out) | Matmul Tot |')
    print(f'| :--- | :---: | ---: | ---: | ---: | ---: |')
    for size in model_sizes:
        for ctx in contexts:
            df = dataframes[f'forward_{size}_ctx{ctx}_{NVTX_PROJ_SUFFIX}'] 
            softmax_time = df.loc[df['Range'] == ':attention softmax']['Proj Avg (ms)'].item()
            score_mm_time = df.loc[df['Range'] == ':attention score matmul']['Proj Avg (ms)'].item()
            out_mm_time = df.loc[df['Range'] == ':attention output matmul']['Proj Avg (ms)'].item()
            total_mm = out_mm_time + score_mm_time
            
            print(f'| {size} | {ctx} | {softmax_time:.2f} | {score_mm_time:.2f} | {out_mm_time:.2f} | {total_mm:.2f} |')
    print()


def model_compile(benchmarks, model_sizes, contexts):
    compile_dir = 'outputs/compile'

    print(f'| Bench | Model Size | Context Length | Eager | Compiled | Speedup (%) |')
    print(f'| :--- | :--- | :--- | ---: | ---: | ---: |')
    for bench in benchmarks:
        for size in model_sizes:
            for ctx in contexts:
                label=f'{bench}_{size}_ctx{ctx}'
                with open(f'{compile_dir}/{label}_compile.json', 'r') as cf:
                    obj = json.load(cf)
                    compile_time = mean(obj['times'])
                with open(f'{compile_dir}/{label}_eager.json', 'r') as ef:
                    obj = json.load(ef)
                    eager_time = mean(obj['times'])

                print(f'| {bench} | {size} | {ctx} | {eager_time:.2f} | {compile_time:.2f} | {eager_time/compile_time*100 - 100:.2f} % |')
    print()


def attn_kernel():
    print(f'| Context Length | Model Size | Bench | Naive | Compiled | Triton | Compiled Speedup | Triton Speedup |')
    print(f'| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |')
    with open('outputs/flash/triton_flash_bench.json', 'r') as f:
        output_obj = json.load(f)

    for s in range(7, 17):
        seq_len = 2 ** s
        for d in range(4, 8):
            embed_dim = 2 ** d
            for dtype in [torch.bfloat16, torch.float32]:
                label=str((seq_len, embed_dim, dtype))
                result = output_obj[label]

                for bench in ['fwd', 'bck', 'full']:
                    naive = result[f'{bench}_naive_time']
                    pytorch = result[f'{bench}_pytorch_time']
                    triton = result[f'{bench}_triton_time']

                    naive_str = '' if naive is None else f'{naive:.2f}'
                    pytorch_str = '' if pytorch is None else f'{pytorch:.2f}'
                    triton_str = '' if triton is None else f'{triton:.2f}'

                    pytorch_speedup = '' if naive is None else f'{naive / pytorch:.2f} x'
                    triton_speedup = '' if naive is None else f'{naive / triton:.2f} x'

                    print(f'| {seq_len} | {embed_dim} | {bench} | {naive_str} | {pytorch_str} | {triton_str} | {pytorch_speedup} | {triton_speedup}')
    print()


def main():
    # nsys_files = get_nsys_files()
    # print(f'---- generative csvs ----')
    # [nsys_to_csv(p) for p in nsys_files]
    build_tables()


if __name__ == '__main__':
    main()