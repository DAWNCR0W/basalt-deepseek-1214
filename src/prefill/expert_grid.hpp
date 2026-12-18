#pragma once
#include "basalt/prefill/moe_mmq.hpp"
namespace basalt::prefill::mmq {
struct Scratch {
    int* extra;
    size_t extra_words;
    int* tail;
    size_t tail_words;
    int threshold;
    int* packed;
    int* spare[3] = {};
    size_t lengths[3] = {};
};
struct EdgeRows {
    const int32_t *tokens, *positions;
    const float* weights;
    int first;
    float *hi, *lo;
};
// One layer per call. Each matrix consumes exactly 45 MiB of scratch.
bool dense_device();
bool project_input_pair(const int* w,const int* y,float* kv,float* qr,float* tmp,void* st);
bool shared_dense(const int* w,const int* y,float* dst,float* tmp,void* st,bool down,bool full);
bool project_output_groups(const int* w,const int* y,float* dst,float* tmp,void* st);
void dense_pack(const void* x,int* out,int r,int k,void* st);
bool dense_run(const int* w,const int* x,float* dst,int r,int k,int m,int mode,void* st);
// DeepSeek ahead path only. Bounds are the host copy of Product::bounds for this group.
// Input is either [rows,cols] or [rows,2,cols] for clamped SwiGLU.
// cols is a positive multiple of 128. The output uses standard MMQ D4.
void quantize_128(const float* x,void* y,int rows,int cols,float limit,bool gate,void* st);
bool expert_grid(const Product &p,const int32_t* bounds,int order,int width,void* stream,
                 int fast=0,const EdgeRows* edge=nullptr,bool* reduced=nullptr,const Scratch* scratch=nullptr);
}
