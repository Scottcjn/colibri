/* Microbench for the idot kernels and the S=1 int4 threshold decision (g_i4s).
 * Compares the full matmul_qt dispatch paths at GLM-5.2-like expert shapes:
 *   A) f32 dequant path   (matmul_i4, what g_i4s=2 gives at S=1)
 *   B) idot path          (qrow_i8 + matmul_i4_idot, what g_i4s=1 gives)
 * plus raw dot_i8i8 / dot_i4i8 throughput of whatever IDOT_KERNEL compiled in.
 *
 * Build:  gcc -O3 -march=native -fopenmp bench_idot.c -o bench_idot -lm
 *         (PowerPC: -mcpu=native; force scalar with -mno-vsx -mno-altivec)
 * Run:    OMP_NUM_THREADS=16 ./bench_idot */
#define main coli_glm_main_unused
#include "glm.c"
#undef main

static double bench_dot8(const int8_t *W, const int8_t *x, int O, int I, int reps){
    double t0=now_s(); volatile int64_t sink=0;
    for(int r=0;r<reps;r++) for(int o=0;o<O;o++) sink+=dot_i8i8(W+(int64_t)o*I,x,I);
    (void)sink; return now_s()-t0;
}
static double bench_dot4(const uint8_t *W, const int8_t *x, int O, int I, int reps){
    int rb=(I+1)/2; double t0=now_s(); volatile int64_t sink=0;
    for(int r=0;r<reps;r++) for(int o=0;o<O;o++) sink+=dot_i4i8(W+(int64_t)o*rb,x,I);
    (void)sink; return now_s()-t0;
}

int main(void){
    const int I=6144, O=1536, reps=200;           /* ~GLM-5.2 expert gate/up shape */
    int rb=(I+1)/2;
    int8_t  *W8=malloc((size_t)O*I);
    uint8_t *W4=malloc((size_t)O*rb);
    float   *Wf_s=malloc(O*sizeof(float));
    float   *xf=malloc(I*sizeof(float));
    float   *y=malloc(O*sizeof(float));
    int8_t  *xq=malloc(I);
    srand(42);
    for(int64_t i=0;i<(int64_t)O*I;i++) W8[i]=(int8_t)(rand()%256-128);
    for(int64_t i=0;i<(int64_t)O*rb;i++) W4[i]=(uint8_t)(rand()&0xFF);
    for(int i=0;i<O;i++) Wf_s[i]=0.01f;
    for(int i=0;i<I;i++) xf[i]=(float)(rand()%2000-1000)/500.f;

    double ops=(double)O*I*2.0*reps;
    double t=bench_dot8(W8,xq,O,I,reps);
    printf("dot_i8i8 (%s): %.2f Gops/s\n",IDOT_KERNEL,ops/t/1e9);
    t=bench_dot4(W4,xq,O,I,reps);
    printf("dot_i4i8 (%s): %.2f Gops/s\n",IDOT_KERNEL,ops/t/1e9);

    /* the S=1 decision, full dispatch cost including qrow_i8 quantization */
    QT q={0}; q.fmt=2; q.q4=W4; q.s=Wf_s; q.O=O; q.I=I;
    double t0=now_s();
    for(int r=0;r<reps;r++){ g_idot=0; matmul_qt(y,xf,&q,1); }
    double tf32=now_s()-t0;
    t0=now_s();
    for(int r=0;r<reps;r++){ g_idot=1; g_i4s=1; matmul_qt(y,xf,&q,1); }
    double tidot=now_s()-t0;
    printf("S=1 int4 matmul [%dx%d]: f32-path %.3f ms/call | idot-path %.3f ms/call | speedup %.2fx\n",
           O,I,tf32*1000/reps,tidot*1000/reps,tf32/tidot);
    return 0;
}
