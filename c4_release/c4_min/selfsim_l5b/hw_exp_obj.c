/* the same exp64.c text over the hardware ops, symbols prefixed hw_ */
#define lsr hw_lsr
#define f64_add hw_f64_add
#define f64_sub hw_f64_sub
#define f64_mul hw_f64_mul
#define f64_div hw_f64_div
#define f64_lt hw_f64_lt
#define f64_eq hw_f64_eq
#define f64_iszero hw_f64_iszero
#define f64_from_int hw_f64_from_int
#define f64_to_int hw_f64_to_int
#define f32_add hw_f32_add
#define f32_sub hw_f32_sub
#define f32_mul hw_f32_mul
#define f32_div hw_f32_div
#define f32_lt hw_f32_lt
#define f32_eq hw_f32_eq
#define f32_from_int hw_f32_from_int
#define f64_to_f32 hw_f64_to_f32
#define f32_to_f64 hw_f32_to_f64
#define f64_set hw_f64_set
#define exp64 hw_exp64
#define exp32 hw_exp32
#include "hwfloat.c"
#include "exp64.c"
