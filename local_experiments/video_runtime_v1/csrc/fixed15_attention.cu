#ifdef TRANSFER_PREFETCH_128
#define COPY_GLOBAL "cp.async.cg.shared.global.L2::128B"
#else
#define COPY_GLOBAL "cp.async.cg.shared.global"
#endif

#include <math_constants.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

using bf = __nv_bfloat16;
constexpr int summary_words=1024+256+48;
struct Four {float x[4];};
struct A {unsigned x[4];};
struct B {unsigned x[2];};

__device__ __forceinline__ void mma(Four &c, A a, B b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x[0]),"+f"(c.x[1]),"+f"(c.x[2]),"+f"(c.x[3])
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b.x[0]),"r"(b.x[1]));
}
__device__ __forceinline__ unsigned packed(const bf *p) {
    return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ unsigned pairbf(float a,float b) {
    unsigned u;
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(u):"f"(a),"f"(b));
    return u;
}
__device__ __forceinline__ float exp2ptx(float x) {
    float r; asm("ex2.approx.ftz.f32 %0,%1;":"=f"(r):"f"(x));return r;
}
__device__ __forceinline__ int tile(int row,int col) {
    return row*128 + (col ^ ((row&7)*8));
}
__device__ __forceinline__ void stage(bf* dst,const bf* src,int page,int h) {
    #pragma unroll
    for(int i=threadIdx.x;i<64*16;i+=128) {
        int row=i/16, col=i%16*8;
        unsigned ptr=__cvta_generic_to_shared(dst+tile(row,col));
        asm volatile(COPY_GLOBAL " [%0],[%1],16;" :: "r"(ptr),
            "l"(src+((page*64+row)*12+h)*128+col));
    }
}
namespace tailops {
struct A {unsigned v[4];};
struct B {unsigned v[2];};
struct C {float v[4];};
__device__ __forceinline__ void mma(C &c,A a,B b){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(c.v[0]),"+f"(c.v[1]),"+f"(c.v[2]),"+f"(c.v[3])
        :"r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
__device__ __forceinline__ unsigned pair(float x,float y){
    unsigned v;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(v):"f"(x),"f"(y));return v;
}
__device__ __forceinline__ B operand(const bf* v,int stride,int pg,int end,int pair_lane){
    B b;
    #pragma unroll
    for(int j=0;j<2;j++){
        int n=pg+2*pair_lane+8*j;
        float x=n<end?__bfloat162float(v[n*stride]):0.f;
        float y=n+1<end?__bfloat162float(v[(n+1)*stride]):0.f;
        b.v[j]=pair(x,y);
    }
    return b;
}
__device__ __forceinline__ float ex(float v){float o;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(o):"f"(v));return o;}
__device__ __forceinline__ float divide(float a,float b){
    float c;asm("div.full.f32 %0,%1,%2;":"=f"(c):"f"(a),"f"(b));return c;
}
// The two normalizers are bounded on valid tiles. Reuse the reciprocal
// across all 128 channels (invalid exact tiles are still replayed).
__device__ __forceinline__ float reciprocal(float x) {
    float y; asm("rcp.approx.f32 %0,%1;":"=f"(y):"f"(x));return y;
}
__device__ __forceinline__ unsigned tf(float x){
    unsigned u;asm("cvt.rna.tf32.f32 %0,%1;":"=r"(u):"f"(x));return u;
}
__device__ __forceinline__ void project(C& c,A a,B b){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(c.v[0]),"+f"(c.v[1]),"+f"(c.v[2]),"+f"(c.v[3])
        :"r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
template<bool transfer=false, bool biased=false, bool planes=false>
__device__ __forceinline__ void tail(const bf* Q,const bf* KEY,const bf* MEAN,const bf* DETAIL,const int* ids,
                     bf* out,const bf* basis,const float* exact,const float* le,uint4* sm,int p,int hp,int count,const unsigned* mask,bool has_anchor,const float* log_sizes=nullptr){
    const int heads=transfer ? gridDim.y : 12;
    int h=blockIdx.y,t=blockIdx.x,l=threadIdx.x%32,w=threadIdx.x/32,g=l/4,z=l%4,row=t*64+w*16+g;
    A q[8];C am[16]={},ac={};float mx[2]={-1e30f,-1e30f},den[2]={};
    #pragma unroll
    for(int k=0;k<8;k++)
        #pragma unroll
        for(int j=0;j<4;j++)
            q[k].v[j]=*reinterpret_cast<const unsigned*>(Q+((row+8*(j%2))*heads+h)*128+k*16+j/2*8+z*2);
    // One slab holds a 64-representative K tile, 16 means and three 16x8 detail tiles.
    constexpr int words=summary_words;
    using Slot=uint4[words];
    Slot* slab=reinterpret_cast<Slot*>(sm);
    int tiles=(p+15)/16;
    // The first 16 pages are exact. Tile 1 is already in shared slot 0.
    auto compute_tile=[&](int step, auto shape){
        constexpr bool first=decltype(shape)::value;
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(step+1<tiles){
            int next=step+1;
            const uint4* input=reinterpret_cast<const uint4*>(KEY)+(h*tiles+next)*words;
            for(int i=threadIdx.x;i<words;i+=128){
                unsigned addr=__cvta_generic_to_shared(slab[1-(next%2)]+i);
                asm volatile(COPY_GLOBAL " [%0],[%1],16;"::"r"(addr),"l"(input+i));
            }
        }
        asm volatile("cp.async.commit_group;":::"memory");
        [[maybe_unused]] int pg=16*step;
        uint4* data=slab[1-(step%2)];
        C score[8]={};
        #pragma unroll
        for(int k=0;k<8;k++){
            #pragma unroll
            for(int n=first ? 4 : 0;n<8;n+=2){
                uint4 v=data[(k*4+n/2)*32+l];
                mma(score[n],q[k],B{{v.x,v.y}});mma(score[n+1],q[k],B{{v.z,v.w}});
            }
        }
        // Within each eight-page group, lane z owns pages 2*z and 2*z+1.
        unsigned lane_mask=0;
        [[maybe_unused]] float4 sizes[4];
        if constexpr (biased){
            // Packed path: the selected mask and the last partial page are
            // already reflected in the padded log-multiplicity table.
            const float4* group=reinterpret_cast<const float4*>(log_sizes)
                                +((h*gridDim.x+t)*tiles+step)*16;
            sizes[0]=group[2*z];   sizes[1]=group[2*z+1];
            sizes[2]=group[2*z+8]; sizes[3]=group[2*z+9];
        } else lane_mask=mask[pg/32]>>((pg%32)+2*z);
        A hi[4],lo[4];float fade[2];
        #pragma unroll
        for(int r=0;r<2;r++){
            float nm=mx[r];
            #pragma unroll
            for(int n=0;n<8;n++)
                #pragma unroll
                for(int j=0;j<2;j++){
                    float v=(first && n<4) || (lane_mask & (1u<<(8*(n/4)+(n%4)/2))) ? -CUDART_INF_F
                        : __fmul_rn(score[n].v[r*2+j],0.12751743082459868f);
                    if constexpr (biased) {
                        v+=reinterpret_cast<const float*>(sizes+n/2)[2*(n%2)+j];
                    } else if constexpr (transfer){
                        const int page=pg+2*z+8*(n/4)+(n%4)/2;
                        v=page<p ? v+log_sizes[4*page+2*(n%2)+j] : -CUDART_INF_F;
                    }
                    score[n].v[r*2+j]=v;nm=fmaxf(nm,v);
                }
            nm=fmaxf(nm,__shfl_xor_sync(~0u,nm,1));nm=fmaxf(nm,__shfl_xor_sync(~0u,nm,2));
            fade[r]=ex(mx[r]-nm);mx[r]=nm;
            float partial=0;
            #pragma unroll
            for(int n=0;n<8;n++){
                float a=ex(score[n].v[2*r]-nm),b=ex(score[n].v[2*r+1]-nm);
                score[n].v[2*r]=a;score[n].v[2*r+1]=b;
            }
            #pragma unroll
            for(int chunk=0;chunk<2;chunk++){
                // Four representatives of each page already reside in this lane.
                float a[4],b[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    a[j]=score[4*chunk+j].v[2*r];b[j]=score[4*chunk+j].v[2*r+1];
                }
                float sums[4],diffs[4];
                #pragma unroll
                for(int j=0;j<4;j++){sums[j]=a[j]+b[j];diffs[j]=a[j]-b[j];}
                float left[4]={(sums[0]+a[1])+b[1],(sums[0]-a[1])-b[1],(diffs[0]+a[1])-b[1],(diffs[0]-a[1])+b[1]};
                float right[4]={(sums[2]+a[3])+b[3],(sums[2]-a[3])-b[3],(diffs[2]+a[3])-b[3],(diffs[2]-a[3])+b[3]};
                // The mean coefficient is also the page mass.
                partial+=left[0];partial+=right[0];
                #pragma unroll
                for(int u=0;u<4;u++){
                    float a=left[u],b=right[u];
                    unsigned rounded=pair(a,b);
                    hi[u].v[2*chunk+r]=rounded;
                    lo[u].v[2*chunk+r]=pair(a-__uint_as_float(rounded<<16),b-__uint_as_float(rounded&0xffff0000u));
                }
            }
            partial+=__shfl_xor_sync(~0u,partial,2);partial+=__shfl_xor_sync(~0u,partial,1);
            den[r]=den[r]*fade[r]+partial;
        }
        #pragma unroll
        for(int n=0;n<16;n++){
            uint4 raw=data[1024+n/2*32+l];
            B b=(n&1)?B{{raw.z,raw.w}}:B{{raw.x,raw.y}};
            C c={};mma(c,hi[0],b);mma(c,lo[0],b);
            #pragma unroll
            for(int j=0;j<4;j++)am[n].v[j]=__fmaf_rn(am[n].v[j],fade[j/2],c.v[j]);
        }
        #pragma unroll
        for(int j=0;j<4;j++)ac.v[j]*=fade[j/2];
        #pragma unroll
        for(int u=0;u<3;u++){
            uint2 raw=reinterpret_cast<uint2*>(data+1280)[u*32+l];
            B b={{raw.x,raw.y}};
            C c={};mma(c,hi[1+u],b);mma(c,lo[1+u],b);
            #pragma unroll
            for(int j=0;j<4;j++)ac.v[j]+=c.v[j];
        }
    };
    // Pages 16..23 are exact. Their 32 representatives occupy QK fragments 0..3.
    if(has_anchor)compute_tile(1,std::true_type{});
    else {
        compute_tile(0,std::false_type{});
        compute_tile(1,std::false_type{});
    }
    for(int step=2;step<tiles;step++)compute_tile(step,std::false_type{});
    // The opposite summary slot is free after the final tile's CTA barrier.
    unsigned* stage_words=reinterpret_cast<unsigned*>(slab[1-(tiles%2)]);
    A high,low;
    float inverse[2],rho[2];
    #pragma unroll
    for(int r=0;r<2;r++){
        float safe=fmaxf(den[r],1e-30f);
        inverse[r]=planes ? reciprocal(safe) : safe;
        float lt=den[r]>0?mx[r]+log2f(safe)+4.f:-CUDART_INF_F;
        int local=(row+8*r)%64;
        rho[r]=divide(1.f,1.f+ex(le[local]-lt));
        #pragma unroll
        for(int k=0;k<2;k++){
            float v=planes ? ac.v[2*r+k]*inverse[r] : divide(ac.v[2*r+k],safe);
            high.v[2*k+r]=tf(v);
            low.v[2*k+r]=__float_as_uint(v-__uint_as_float(high.v[2*k+r]));
        }
    }
    #pragma unroll
    for(int n=0;n<16;n++){
        B b={{tf(__bfloat162float(basis[(h*128+n*8+g)*8+2*z])),
              tf(__bfloat162float(basis[(h*128+n*8+g)*8+2*z+1]))}};
        C proj={};project(proj,low,b);project(proj,high,b);
        #pragma unroll
        for(int r=0;r<2;r++){
            int dim=n*8+2*z,local=(row+8*r)%64;
            float result[2];
            #pragma unroll
            for(int j=0;j<2;j++){
                float mean=planes ? am[n].v[2*r+j]*inverse[r] : divide(am[n].v[2*r+j],inverse[r]);
                float tv=mean+proj.v[2*r+j];
                float e=exact[planes ? (n*4+2*r+j)*128+threadIdx.x : local*128+dim+j];
                result[j]=e*(1.f-rho[r])+tv*rho[r];
            }
            stage_words[local*64+(dim/2 ^ ((local&7)*4))]=pair(result[0],result[1]);
        }
    }
    __syncwarp();
    #pragma unroll
    for(int i=l;i<256;i+=32) {
        int row_in_warp=i/16, vec=i%16, local=w*16+row_in_warp;
        uint4 data=*reinterpret_cast<uint4*>(stage_words+local*64+((vec*4)^((local&7)*4)));
        reinterpret_cast<uint4*>(out+((t*64+local)*heads+h)*128)[vec]=data;
    }

}

}
__device__ __forceinline__ void copy_page(uint4 (&target)[2][1024],
                                          const bf* K,const bf* V,int offset) {
    const uint4* fk=reinterpret_cast<const uint4*>(K)+offset;
    const uint4* fv=reinterpret_cast<const uint4*>(V)+offset;
    for(int m=threadIdx.x;m<1024;m+=128){
        unsigned ak=__cvta_generic_to_shared(&target[0][m]);
        unsigned av=__cvta_generic_to_shared(&target[1][m]);
        asm volatile(COPY_GLOBAL " [%0],[%1],16;"::"r"(ak),"l"(fk+m));
        asm volatile(COPY_GLOBAL " [%0],[%1],16;"::"r"(av),"l"(fv+m));
    }
}
// For uncached windows, stage native [token,head,128] KV directly.
// The XOR swizzle lets ldmatrix recover the packed K and transposed V fragments.
template<bool cached_offset>
__device__ __forceinline__ void copy_native(uint4 (&target)[2][1024],const bf* K,const bf* V,
                                              int tok,int h,int heads,int length){
    const uint4* fk=reinterpret_cast<const uint4*>(K)+(cached_offset?tok:(tok*heads+h)*16);
    const uint4* fv=reinterpret_cast<const uint4*>(V)+(cached_offset?tok:(tok*heads+h)*16);
    const int vec=threadIdx.x%16;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        int t=i*8+threadIdx.x/16;
        int m=t*16+(vec^(t&7));
        unsigned ak=__cvta_generic_to_shared(&target[0][m]);
        unsigned av=__cvta_generic_to_shared(&target[1][m]);
        // Zero-fill invalid tokens without advancing beyond the final page.
        int offset=(t<length?t:0)*heads*16+vec;
        int bytes=t<length?16:0;
        asm volatile(COPY_GLOBAL " [%0],[%1],16,%2;"::"r"(ak),"l"(fk+offset),"r"(bytes));
        asm volatile(COPY_GLOBAL " [%0],[%1],16,%2;"::"r"(av),"l"(fv+offset),"r"(bytes));
    }
}
template<bool v>
__device__ __forceinline__ uint4 frag(const uint4* base,int strip,int col,int l) {
    int row=strip*16+(v ? (l&8) : (l>>4)*8)+l%8;
    int vec=col*2+(v ? (l>>4) : ((l>>3)&1));
    unsigned addr=__cvta_generic_to_shared(base+row*16+(vec^(row&7)));
    uint4 x;
    if constexpr(v)
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(addr));
    else
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(addr));
    return x;
}
template<bool has_anchor, bool variable, bool transfer=false, bool own_scale=false, bool native=false, bool aligned8=false, bool planes=false>
__global__ void exact(const bf* Q,const bf* K,const bf* V,const int* ids,
                      bf* O,const bf* summaries,const bf* basis,int* bad,int p,int count, const int* lengths=nullptr, const float* log_sizes=nullptr,const float* own_max=nullptr,const int* starts=nullptr) {
    const int heads=transfer ? gridDim.y : 12;
    const int tiles=transfer ? gridDim.x : 72;
    extern __shared__ uint4 pool[];
    using Slot=uint4[2][1024];
    Slot* slots=reinterpret_cast<Slot*>(pool);
    int t=blockIdx.x,h=blockIdx.y,w=threadIdx.x/32,l=threadIdx.x%32,g=l/4,pair=l%4;
    int row=t*64+w*16+g;
    constexpr bool biased=planes || (aligned8 && (!native || !has_anchor));
    constexpr int words_mask=transfer ? 32 : 16;
    __shared__ unsigned mask[words_mask];
    // Padded positions in the final mask word never contribute to compensation.
    if(!biased && threadIdx.x<words_mask)
        mask[threadIdx.x]=(threadIdx.x==p/32 && p%32)?(~0u<<(p%32)):0u;
    const int* list=ids+(h*tiles+t)*count;
    // Issue the own-page transfer before loading Q and the remaining page offsets.
    __shared__ int2 meta[native ? 128 : 1];
    if constexpr (native) {
        if(threadIdx.x<count) {
            int id=list[threadIdx.x];
            int origin=aligned8 ? (starts[id]*heads+h)*16 : starts[id];
            meta[threadIdx.x]=make_int2(origin,lengths[id]);
        }
        __syncthreads();
        copy_native<aligned8>(slots[count&1],K,V,meta[0].x,h,heads,meta[0].y);
    } else copy_page(slots[count&1], K, V, (list[0]*heads+h)*1024);
    asm volatile("cp.async.commit_group;":::"memory");
    // A Q64 selects 32..64 pages. Each lane retains up to two uint4 offsets.
    int first_offset=(!variable || l<count)?(list[l]*heads+h)*1024:0;
    int second_offset=l+32<count?(list[l+32]*heads+h)*1024:0;
    A q[8];
    #pragma unroll
    for(int k=0;k<8;k++)
        #pragma unroll
        for(int i=0;i<4;i++)
            q[k].x[i]=packed(Q+((row+8*(i%2))*heads+h)*128+16*k+(i/2)*8+2*pair);
    Four out[16]={},cols[8]={};float anchor[2]={};
    for(int step=0;step<count;step++){
        int pg=step;
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(step+1<count){
            int slot=(step+1+count)&1;
            if constexpr (native) {
                int2 next=meta[step+1];
                copy_native<aligned8>(slots[slot],K,V,next.x,h,heads,next.y);
            } else {
                int offset=__shfl_sync(0xffffffff,(step+1)<32?first_offset:second_offset,(step+1)%32);
                if(variable && step+1>=64)offset=(list[step+1]*heads+h)*1024;
                copy_page(slots[slot], K, V, offset);
            }
        }else if(has_anchor){
            // On the last iteration exact reads slot 1, so slot 0 is reusable.
            constexpr int words=summary_words;
            const uint4* first=reinterpret_cast<const uint4*>(summaries)+(h*((p+15)/16)+1)*words;
            for(int i=threadIdx.x;i<words;i+=128){
                unsigned addr=__cvta_generic_to_shared(pool+i);
                asm volatile(COPY_GLOBAL " [%0],[%1],16;"::"r"(addr),"l"(first+i));
            }
        }
        asm volatile("cp.async.commit_group;":::"memory");

        // The first page barrier precedes these writes; the exact guard synchronizes before tail.
        if(!biased && step==0 && threadIdx.x<count){
            int id=list[threadIdx.x];
            atomicOr(mask+id/32,1u<<(id%32));
        }
        Slot& kv=slots[(step+count)&1];
        Four score[8]={};
        if constexpr(native && aligned8 && !has_anchor) {
            // LongLive. Load the four K fragments before issuing this panel's MMAs.
            #pragma unroll
            for(int k=0;k<8;k++) {
                uint4 panel[4];
                #pragma unroll
                for(int n=0;n<4;n++) panel[n]=frag<false>(kv[0],n,k,l);
                #pragma unroll
                for(int n=0;n<4;n++){
                    uint4 u=panel[n];
                    mma(score[n*2],q[k],B{{u.x,u.y}});
                    mma(score[n*2+1],q[k],B{{u.z,u.w}});
                }
            }
        } else {
            #pragma unroll
            for(int k=0;k<8;k++)
                #pragma unroll
                for(int n=0;n<8;n+=2) {
                    uint4 u=native ? frag<false>(kv[0],n/2,k,l) : kv[0][(k*4+n/2)*32+l];
                    B b[2]={{{u.x,u.y}},{{u.z,u.w}}};
                    mma(score[n],q[k],b[0]);mma(score[n+1],q[k],b[1]);
                }
        }
        constexpr float log2_scale=float(1.4426950408889634 / 11.313708498984761);
        if(pg==0) {
            // Round down so the maximum key contributes at least one unit of mass.
            #pragma unroll
            for(int r=0;r<2;r++) {
                float m=-INFINITY;
                #pragma unroll
                for(int n=0;n<8;n++)
                    #pragma unroll
                    for(int j=2*r;j<2*r+2;j++)
                        m=fmaxf(m,__fmul_rd(score[n].x[j],log2_scale));
                m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,2));
                anchor[r]=fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
                if constexpr(own_scale) {
                    float candidate=own_max[(h*tiles+t)*64+w*16+g+8*r];
                    if(candidate>anchor[r]+48.f) anchor[r]=candidate-1.f;
                }
            }
        }
        int valid_tokens=native ? meta[step].y : transfer ? lengths[list[step]] : 64;
        // Only the transfer models whose page lengths are multiples of
        // eight use this path. Mask complete MMA columns before exp2.
        if constexpr (aligned8) {
            if(valid_tokens<64) {
                #pragma unroll
                for(int n=0;n<8;n++) {
                    if(8*n>=valid_tokens) {
                        #pragma unroll
                        for(int r=0;r<4;r++)score[n].x[r]=-CUDART_INF_F;
                    }
                }
            }
        }
        A high[4],low[4];
        #pragma unroll
        for(int n=0;n<8;n++)
            #pragma unroll
            for(int r=0;r<2;r++) {
                float x=exp2ptx(__fmaf_rn(score[n].x[r*2],log2_scale,-anchor[r]));
                float y=exp2ptx(__fmaf_rn(score[n].x[r*2+1],log2_scale,-anchor[r]));
                if constexpr (transfer && !aligned8){
                    if(8*n+2*pair>=valid_tokens)x=0;
                    if(8*n+2*pair+1>=valid_tokens)y=0;
                }
                cols[n].x[r*2]+=x; cols[n].x[r*2+1]+=y;
                unsigned rounded=pairbf(x,y);
                high[n/2].x[2*(n%2)+r]=rounded;
                if constexpr (aligned8)
                    low[n/2].x[2*(n%2)+r]=pairbf(x-__uint_as_float(rounded<<16),y-__uint_as_float(rounded&0xffff0000u));
                else
                    low[n/2].x[2*(n%2)+r]=pairbf(x-__bfloat162float(__float2bfloat16(x)),y-__bfloat162float(__float2bfloat16(y)));
            }
        // Accumulate both BF16 probability terms across selected pages.
        #pragma unroll
        for(int n=0;n<16;n+=2) {
            B b[4][2];
            #pragma unroll
            for(int k=0;k<4;k++) {
                uint4 u=native ? frag<true>(kv[1],k,n/2,l) : kv[1][(k*8+n/2)*32+l];
                b[k][0]=B{{u.x,u.y}}; b[k][1]=B{{u.z,u.w}};
                mma(out[n],high[k],b[k][0]); mma(out[n+1],high[k],b[k][1]);
            }
            #pragma unroll
            for(int k=0;k<4;k++) {
                mma(out[n],low[k],b[k][0]); mma(out[n+1],low[k],b[k][1]);
            }
        }
    }
    __syncthreads();
    float* E=reinterpret_cast<float*>(pool+2656);
    float* L=E+8192;
    int all_ok=1;
    #pragma unroll
    for(int r=0;r<2;r++) {
        // Emulate the four column warps of the reference reduction.
        float partial[4];
        #pragma unroll
        for(int n=0;n<4;n++) {
            float v=cols[n].x[2*r]+cols[n].x[2*r+1];
            v+=cols[n+4].x[2*r];
            v+=cols[n+4].x[2*r+1];
            v+=__shfl_xor_sync(0xffffffff,v,2);
            partial[n]=v+__shfl_xor_sync(0xffffffff,v,1);
        }
        float s=(partial[0]+partial[2])+(partial[1]+partial[3]);
        int idx=(row+8*r)%64;
        all_ok &= (s>=1.f && s<1.21e24f);
        if(pair==0)L[idx]=anchor[r]+log2f(s);
        float inv=planes ? tailops::reciprocal(s) : 0.f;
        #pragma unroll
        for(int n=0;n<16;n++)
            #pragma unroll
            for(int j=0;j<2;j++){
                // The same lane consumes each result after summary attention.
                // Store each scalar across the CTA for contiguous bank accesses.
                if constexpr(planes)
                    E[(n*4+2*r+j)*128+threadIdx.x]=inv*out[n].x[2*r+j];
                else
                    E[idx*128+n*8+pair*2+j]=tailops::divide(out[n].x[2*r+j],s);
            }
    }
    int valid=__syncthreads_and(all_ok);
    if(!threadIdx.x)bad[h*tiles+t]=!valid;
    if(valid && !has_anchor){
        const uint4* first=reinterpret_cast<const uint4*>(summaries)+h*((p+15)/16)*summary_words;
        for(int i=threadIdx.x;i<summary_words;i+=128){
            unsigned addr=__cvta_generic_to_shared(pool+summary_words+i);
            asm volatile(COPY_GLOBAL " [%0],[%1],16;"::"r"(addr),"l"(first+i));
        }
        asm volatile("cp.async.commit_group;":::"memory");
    }
    if(valid)tailops::tail<transfer,biased,planes>(Q,summaries,nullptr,nullptr,ids,O,basis,E,L,pool,p,p,count,mask,has_anchor,log_sizes);
    else asm volatile("cp.async.wait_group 0;":::"memory");
}
template<bool has_anchor,bool variable>
int launch(const bf*q,const bf*k,const bf*v,const int*ids,bf*out,const bf*summaries,const bf*basis,int*bad,int p,int count,cudaStream_t stream){
    constexpr int bytes=2656*16+(8192+64)*4;
    static thread_local int configured=-1;
    int device;
    auto status=cudaGetDevice(&device);
    if(status!=cudaSuccess)return status;
    if(configured!=device){
        status=cudaFuncSetAttribute(exact<has_anchor,variable>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(status!=cudaSuccess)return status;
        configured=device;
    }
    exact<has_anchor,variable><<<dim3(72,12),128,bytes,stream>>>(q,k,v,ids,out,summaries,basis,bad,p,count);
    return cudaGetLastError();
}



extern "C" int run(const bf*q,const bf*k,const bf*v,const int*ids,bf*out,const bf*summaries,const bf*basis,int*bad,int p,int count,cudaStream_t stream){
    return launch<true,false>(q,k,v,ids,out,summaries,basis,bad,p,count,stream);
}
extern "C" int run_variable(const bf*q,const bf*k,const bf*v,const int*ids,bf*out,const bf*summaries,const bf*basis,int*bad,int p,int count,bool has_anchor,cudaStream_t stream){
    if(has_anchor)return launch<true,true>(q,k,v,ids,out,summaries,basis,bad,p,count,stream);
    return launch<false,true>(q,k,v,ids,out,summaries,basis,bad,p,count,stream);
}

// One CTA copies 16 tokens of one head. The shared transpose feeds aligned
// fragment stores after the native cache write.
__global__ void commit_tile(const uint4* kg,const uint4* vg,uint4* k,uint4* v,
                            uint4* pk,uint4* pv,int start,int sk0,int sk1,int sv0,int sv1) {
    __shared__ ushort2 ks[16][65],vs[16][65];
    int page=blockIdx.x, head=blockIdx.y, strip=blockIdx.z, t=threadIdx.x;
    int slot=start+page;
    if (slot>=360) slot-=336;
    for(int j=t;j<256;j+=128) {
        int row=j/16, col=j%16;
        int token=page*64+strip*16+row;
        uint4 a=kg[(head*sk0+token*sk1)/8+col];
        uint4 b=vg[(head*sv0+token*sv1)/8+col];
        int dst=((slot*64+strip*16+row)*12+head)*16+col;
        k[dst]=a;v[dst]=b;
        #pragma unroll
        for(int n=0;n<4;++n) {
            ks[row][4*col+n]=reinterpret_cast<ushort2*>(&a)[n];
            vs[row][4*col+n]=reinterpret_cast<ushort2*>(&b)[n];
        }
    }
    __syncthreads();
    for(int j=t;j<256;j+=128) {
        uint4 a,b;
        #pragma unroll
        for(int u=0;u<8;++u) {
            int lane=j%32, red=2*(lane%4)+8*(u/2%2)+u%2;
            int col=8*(u/4)+lane/4;
            int kd=j/32*16+red, vd=j/32*16+col;
            ushort2 ak=ks[col][kd/2],bv=vs[red][vd/2];
            reinterpret_cast<unsigned short*>(&a)[u]=(kd%2)?ak.y:ak.x;
            reinterpret_cast<unsigned short*>(&b)[u]=(vd%2)?bv.y:bv.x;
        }
        int base=(slot*12+head)*1024;
        pk[base+j/32*128+strip*32+j%32]=a;
        pv[base+strip*256+j]=b;
    }
}
extern "C" int commit_fixed15(const void* kg,const void* vg,void* k,void* v,void* pk,void* pv,
                      int start,int sk0,int sk1,int sv0,int sv1,cudaStream_t stream) {
    commit_tile<<<dim3(72,12,4),128,0,stream>>>((const uint4*)kg,(const uint4*)vg,
        (uint4*)k,(uint4*)v,(uint4*)pk,(uint4*)pv,start,sk0,sk1,sv0,sv1);
    return cudaGetLastError();
}

// Pack the current 72 pages and the representative summary for this call.
using halfbits=unsigned short;
template<bool PackedK, bool Transfer=false>
__device__ __forceinline__ void copy_frag(const uint4* k,const uint4* v,uint4* pk,uint4* pv,int first,int id,int heads=12,const int* starts=nullptr,const int* lengths=nullptr) {
    __shared__ __align__(16) halfbits keys[16][136],values[16][136];
    int page=first+id/(4*heads), head=id%heads, strip=id/heads%4;
    int t=threadIdx.x, lane=t%32;
    #pragma unroll
    for(int i=t;i<256;i+=128) {
        int row=i/16,col=i%16;
        int token=strip*16+row;
        bool valid=!Transfer || token<lengths[page];
        int src=((((Transfer?starts[page]:page*64)+token)*heads+head)*16+col);
        if constexpr (!PackedK) *reinterpret_cast<uint4*>(&keys[row][col*8])=valid?k[src]:make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(&values[row][col*8])=valid?v[src]:make_uint4(0,0,0,0);
    }
    __syncthreads();
    #pragma unroll
    for(int j=t;j<256;j+=128){
        int col=(j/32)*16,quad=lane/8;
        unsigned ka=__cvta_generic_to_shared(&keys[(quad/2)*8+lane%8][col+(quad%2)*8]);
        unsigned va=__cvta_generic_to_shared(&values[(quad%2)*8+lane%8][col+(quad/2)*8]);
        uint4 a,b;
        if constexpr (!PackedK) asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(ka));
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"r"(va));
        int base=(page*heads+head)*1024;
        if constexpr (!PackedK) pk[base+(j/32)*128+strip*32+lane]=a;
        pv[base+strip*256+j]=b;
    }
}

__global__ void pack_transfer(const uint4* k,const uint4* v,uint4* pk,uint4* pv,const int* starts,const int* lengths,int first,int heads) {
    copy_frag<false,true>(k,v,pk,pv,first,blockIdx.x,heads,starts,lengths);
}
extern "C" int transfer_pack(const uint4* k,const uint4* v,uint4* pk,uint4* pv,const int* starts,const int* lengths,int first,int pages,int heads,cudaStream_t stream) {
    pack_transfer<<<(pages-first)*heads*4,128,0,stream>>>(k,v,pk,pv,starts,lengths,first,heads);
    return cudaGetLastError();
}
template<bool ReuseHistory, bool PackedK=false, bool Transfer=false>
__device__ __forceinline__ void prepare_tiles(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
                        const uint4* reps,const uint4* mean,const halfbits* detail,
                        uint4* summary,int pages,int hp,int first_page=0,int heads=12,const int* starts=nullptr,const int* lengths=nullptr) {
    int id=blockIdx.x, t=threadIdx.x,tiles=(pages+15)/16;
    int dirty=Transfer?(pages-first_page)*heads*4:72*48;
    if(id<dirty){
        copy_frag<PackedK,Transfer>(k,v,pk,pv,Transfer?first_page:pages-72,id,heads,starts,lengths);
        return;
    }
    id-=dirty;
    int first=Transfer?first_page/16:(ReuseHistory ? (pages-72)/16 : 0);
    int active=tiles-first;
    int h=id/(active*5),tile=first+id/5%active,strip=id%5;
    uint4* dst=summary+(h*tiles+tile)*1328;
    __shared__ __align__(16) halfbits buf[16][136];
    #pragma unroll
    for(int j=t;j<256;j+=128){
        int row=j/16,col=j%16,page=tile*16+row;
        uint4 val={};
        if(strip==4){if(page<pages)val=mean[(h*hp+page)*16+col];}
        else{
            // Pack each page into one lane of the compensation QK result.
            int pos=strip*16+row;
            int page_in_tile=8*(pos/32)+2*((pos%8)/2)+(pos%32)/16;
            int token=tile*64+4*page_in_tile+2*((pos/8)%2)+pos%2;
            if(token<pages*4)val=reps[(h*hp*4+token)*16+col];
        }
        *reinterpret_cast<uint4*>(&buf[row][col*8])=val;
    }
    __syncthreads();
    #pragma unroll
    for(int j=t;j<256;j+=128){
        int lane=t%32, col=j/32*16,quad=lane/8;
        uint4 raw;
        if(strip==4){
            unsigned addr=__cvta_generic_to_shared(&buf[(quad%2)*8+lane%8][col+quad/2*8]);
            asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(raw.x),"=r"(raw.y),"=r"(raw.z),"=r"(raw.w):"r"(addr));
            dst[1024+j]=raw;
        }else{
            unsigned addr=__cvta_generic_to_shared(&buf[(quad/2)*8+lane%8][col+quad%2*8]);
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(raw.x),"=r"(raw.y),"=r"(raw.z),"=r"(raw.w):"r"(addr));
            dst[j/32*128+strip*32+lane]=raw;
        }
    }
    if(strip==4 && t<96){
        uint2 raw;
        int lane=t%32,u=t/32;
        #pragma unroll
        for(int b=0;b<4;b++){
            int page=tile*16+2*(lane%4)+8*(b/2)+b%2;
            reinterpret_cast<halfbits*>(&raw)[b]=page<pages?detail[((h*hp+page)*3+u)*8+lane/4]:0;
        }
        reinterpret_cast<uint2*>(dst+1280)[t]=raw;
    }
}
__global__ void prepare(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
                        const uint4* reps,const uint4* mean,const halfbits* detail,
                        uint4* summary,int pages,int hp) {
    prepare_tiles<false>(k,v,pk,pv,reps,mean,detail,summary,pages,hp);
}
__global__ void prepare_current(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
                        const uint4* reps,const uint4* mean,const halfbits* detail,
                        uint4* summary,int pages,int hp) {
    prepare_tiles<true>(k,v,pk,pv,reps,mean,detail,summary,pages,hp);
}
extern "C" int prepare_fixed15(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
                   const uint4* reps,const uint4* mean,const halfbits* detail,uint4* summary,
                   int pages,int hp,cudaStream_t stream){
    prepare<<<72*48+12*((pages+15)/16)*5,128,0,stream>>>(k,v,pk,pv,reps,mean,detail,summary,pages,hp);
    return cudaGetLastError();
}
extern "C" int prepare_current_fixed15(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
                   const uint4* reps,const uint4* mean,const halfbits* detail,uint4* summary,
                   int pages,int hp,cudaStream_t stream){
    prepare_current<<<72*48+12*(((pages+15)/16)-(pages-72)/16)*5,128,0,stream>>>(k,v,pk,pv,reps,mean,detail,summary,pages,hp);
    return cudaGetLastError();
}

template<bool ReuseHistory>
__global__ void prepare_packed_k(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
                                 const uint4* reps,const uint4* mean,const halfbits* detail,
                                 uint4* summary,int pages,int hp) {
    prepare_tiles<ReuseHistory,true>(k,v,pk,pv,reps,mean,detail,summary,pages,hp);
}
extern "C" int prepare_v_fixed15(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
                                 const uint4* reps,const uint4* mean,const halfbits* detail,
                                 uint4* summary,int pages,int hp,bool reuse,cudaStream_t stream) {
    int tiles=(pages+15)/16-(reuse?(pages-72)/16:0);
    int blocks=72*48+12*tiles*5;
    if(reuse) prepare_packed_k<true><<<blocks,128,0,stream>>>(k,v,pk,pv,reps,mean,detail,summary,pages,hp);
    else prepare_packed_k<false><<<blocks,128,0,stream>>>(k,v,pk,pv,reps,mean,detail,summary,pages,hp);
    return cudaGetLastError();
}

extern "C" int transfer_attention(const bf* q,const bf* k,const bf* v,const int* ids,
        bf* out,const bf* summary,const bf* basis,int* flags,const int* lengths,
        const float* log_sizes,int heads,int tiles,int pages,int count,cudaStream_t stream) {
    constexpr int shared_bytes=2656*16+(8192+64)*4;
    auto status=cudaFuncSetAttribute(exact<false,true,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if(status!=cudaSuccess)return status;
    exact<false,true,true><<<dim3(tiles,heads),128,shared_bytes,stream>>>(q,k,v,ids,out,summary,basis,flags,
        pages,count,lengths,log_sizes);
    return cudaGetLastError();
}

extern "C" int transfer_native_attention(const bf* q,const bf* k,const bf* v,const int* ids,
        bf* out,const bf* summary,const bf* basis,int* flags,const int* lengths,
        const float* log_sizes,const int* starts,int heads,int tiles,int pages,int count,cudaStream_t stream) {
    constexpr int shared_bytes=2656*16+(8192+64)*4;
    auto status=cudaFuncSetAttribute(exact<true,true,true,false,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if(status!=cudaSuccess)return status;
    exact<true,true,true,false,true><<<dim3(tiles,heads),128,shared_bytes,stream>>>(q,k,v,ids,out,summary,basis,flags,
        pages,count,lengths,log_sizes,nullptr,starts);
    return cudaGetLastError();
}

extern "C" int transfer_aligned_attention(const bf* q,const bf* k,const bf* v,const int* ids,
        bf* out,const bf* summary,const bf* basis,int* flags,const int* lengths,
        const float* log_sizes,int heads,int tiles,int pages,int count,cudaStream_t stream) {
    constexpr int shared_bytes=2656*16+(8192+64)*4;
    auto status=cudaFuncSetAttribute(exact<false,true,true,false,false,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if(status!=cudaSuccess)return status;
    exact<false,true,true,false,false,true><<<dim3(tiles,heads),128,shared_bytes,stream>>>(q,k,v,ids,out,summary,basis,flags,
        pages,count,lengths,log_sizes);
    return cudaGetLastError();
}

extern "C" int transfer_aligned_native_attention(const bf* q,const bf* k,const bf* v,const int* ids,
        bf* out,const bf* summary,const bf* basis,int* flags,const int* lengths,
        const float* log_sizes,const int* starts,int heads,int tiles,int pages,int count,cudaStream_t stream) {
    constexpr int shared_bytes=2656*16+(8192+64)*4;
    // LongLive has a 14-page anchor. Retain tile 0 and use the supplied
    // per-query bias for all 16-page summary tiles, including its partial page.
    if(heads==24) {
        auto status=cudaFuncSetAttribute(exact<false,true,true,false,true,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
        if(status!=cudaSuccess)return status;
        exact<false,true,true,false,true,true><<<dim3(tiles,heads),128,shared_bytes,stream>>>(q,k,v,ids,out,summary,basis,flags,
            pages,count,lengths,log_sizes,nullptr,starts);
        return cudaGetLastError();
    }
    auto status=cudaFuncSetAttribute(exact<true,true,true,false,true,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if(status!=cudaSuccess)return status;
    exact<true,true,true,false,true,true><<<dim3(tiles,heads),128,shared_bytes,stream>>>(q,k,v,ids,out,summary,basis,flags,
        pages,count,lengths,log_sizes,nullptr,starts);
    return cudaGetLastError();
}

extern "C" int transfer_plane_attention(const bf* q,const bf* k,const bf* v,const int* ids,
        bf* out,const bf* summary,const bf* basis,int* flags,const int* lengths,
        const float* bias,const int* starts,int heads,int tiles,int pages,int count,cudaStream_t stream) {
    constexpr int shared_bytes=2656*16+(8192+64)*4;
    auto status=cudaFuncSetAttribute(exact<true,true,true,false,true,true,true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if(status!=cudaSuccess)return status;
    exact<true,true,true,false,true,true,true><<<dim3(tiles,heads),128,shared_bytes,stream>>>(
        q,k,v,ids,out,summary,basis,flags,pages,count,lengths,bias,nullptr,starts);
    return cudaGetLastError();
}

extern "C" int transfer_scaled_attention(const bf* q,const bf* k,const bf* v,const int* ids,
        bf* out,const bf* summary,const bf* basis,int* flags,const int* lengths,
        const float* log_sizes,const float* own_max,int heads,int tiles,int pages,int count,cudaStream_t stream) {
    constexpr int shared_bytes=2656*16+(8192+64)*4;
    auto status=cudaFuncSetAttribute(exact<false,true,true,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if(status!=cudaSuccess)return status;
    exact<false,true,true,true><<<dim3(tiles,heads),128,shared_bytes,stream>>>(q,k,v,ids,out,summary,basis,flags,
        pages,count,lengths,log_sizes,own_max);
    return cudaGetLastError();
}


__global__ void transfer_encode_kernel(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
        const uint4* keys,const uint4* mean,const halfbits* detail,uint4* summary,
        const int* starts,const int* lengths,int first,int pages,int heads){
    prepare_tiles<false,false,true>(k,v,pk,pv,keys,mean,detail,summary,pages,pages,first,heads,starts,lengths);
}
extern "C" int transfer_encode(const uint4* k,const uint4* v,uint4* pk,uint4* pv,
        const uint4* keys,const uint4* mean,const halfbits* detail,uint4* summary,
        const int* starts,const int* lengths,int first,int pages,int heads,cudaStream_t stream){
    int blocks=heads*((pages-first)*4+5*((pages+15)/16-first/16));
    transfer_encode_kernel<<<blocks,128,0,stream>>>(k,v,pk,pv,keys,mean,detail,summary,starts,lengths,first,pages,heads);
    return cudaGetLastError();
}

#include "online_retry.cuh"
