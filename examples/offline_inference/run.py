#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 文件名：simple_demo.py

from vllm import LLM, SamplingParams
import time

def main():
    # 指定使用XPU设备
    llm = LLM(
        model="Qwen/Qwen2.5-1.5B-Instruct",  # 示例模型，大小合适
        dtype="float16",
        trust_remote_code=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.8,
        max_model_len=1024,
        disable_log_stats=False,
        max_parallel_loading_workers=1,  # 限制并行加载worker数
    )
    # 简单推理测试
    outputs = llm.generate(
        ["Hello, vLLM!"],
        SamplingParams(max_tokens=50)
    )
    
    print(f"输出: {outputs[0].outputs[0].text}")
    
    # # 定义采样参数
    # sampling_params = SamplingParams(
    #     temperature=0.7,
    #     top_p=0.9,
    #     max_tokens=256,
    # )
    # 
    # # 准备提示词
    # prompts = [
    #     "请用中文解释人工智能是什么。",
    #     "法国的首都是哪里？",
    #     "写一个简单的Python函数计算斐波那契数列。"
    # ]
    # 
    # print("=" * 50)
    # print("开始推理...")
    # start_time = time.time()
    # 
    # # 执行推理
    # outputs = llm.generate(prompts, sampling_params)
    # 
    # # 打印结果
    # for i, output in enumerate(outputs):
    #     print(f"\n提示 {i+1}: {prompts[i]}")
    #     print(f"回答: {output.outputs[0].text}")
    #     print("-" * 30)
    # 
    # elapsed_time = time.time() - start_time
    # print(f"\n总耗时: {elapsed_time:.2f}秒")
    # print("=" * 50)

if __name__ == "__main__":
    # 对于spawn方法，有时需要freeze_support
    from multiprocessing import freeze_support
    freeze_support()  # Windows或spawn方法需要
    main()

