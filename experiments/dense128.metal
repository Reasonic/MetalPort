// Full noncausal attention. Each SIMD group owns 16 query rows.
// Q and result use BTHD, packed K/V use BHSD, D = 128.
using namespace mlx::steel;
const int b = threadgroup_position_in_grid.z;
const int h = threadgroup_position_in_grid.y;
const int row = (thread_position_in_grid.x >> 5) * 16;
const int heads = query_shape[2], rows = query_shape[1], n = keys_shape[2];

const int pitch = 128*heads;
const int start = (b * rows + row)*pitch + h*128;
const int lane = int(thread_index_in_simdgroup)*8;
const int kvbase = (b*heads + h)*n*128;
using Scores = NAXTile<float,1,BLOCK/16>;
using Result = NAXTile<float,1,8>;
Result acc;
acc.clear();
float2 mxval = float2(-3.402823466e38f);
float2 norm = float2(0);
const short lane_col = Result::NAXFrag_t::get_coord().x;
const float scale = 0.08838834764831845f * 1.44269504089f;
NAXTile<half,1,8> qregs;
if constexpr (PRELOAD) qregs.load(query+start,pitch);
for(int j=0;j<n;j+=BLOCK) {
    Scores s;
    s.clear();
    STEEL_PRAGMA_UNROLL
    for(short pair=0;pair<BLOCK/16;pair+=2) {
        #pragma clang loop unroll_count(4)
        for(short d=0;d<8;d++) {
            NAXTile<half,1,1> a;
            NAXTile<half,2,1> k;
            if constexpr (PRELOAD) a.frag_at(0,0)=qregs.frag_at(0,d);
            else a.load(query+start+16*d,pitch);
            int offset=kvbase+(j+16*pair)*128+d*256+lane;
            k.frag_at(0,0)=*reinterpret_cast<const device metal::vec<half,8>*>(keys+offset);
            k.frag_at(1,0)=*reinterpret_cast<const device metal::vec<half,8>*>(keys+offset+2048);
            Scores::NAXFrag_t::mma(s.frag_at(0,pair),s.frag_at(0,pair+1),
                a.frag_at(0,0),metal::false_type{},k.frag_at(0,0),k.frag_at(1,0),metal::true_type{});
        }
    }
    STEEL_PRAGMA_UNROLL
    for(short i=0;i<BLOCK/2;i++) s.elems()[i] *= scale;
    if (j+BLOCK > valid[0]) {
        STEEL_PRAGMA_UNROLL
        for(short i=0;i<BLOCK/2;i++)
            if(j+16*(i/8)+lane_col+i%4 >= valid[0]) s.elems()[i] = -3.402823466e38f;
    }
    float2 next = mxval;
    s.template row_reduce<MPMax>(next);
    s.template row_bin_op<MPExp>(next);
    float2 adjust = fast::exp2(mxval-next);
    mxval=next;
    norm *= adjust;
    s.template row_reduce<MPAdd>(norm);
    acc.template row_bin_op<MPMul>(adjust);
    if constexpr (SYNC) simdgroup_barrier(mem_flags::mem_none);
    STEEL_PRAGMA_UNROLL
    for(short d=0;d<8;d+=2) {
        if constexpr (SYNC) {if(d==4) threadgroup_barrier(mem_flags::mem_none);}
        STEEL_PRAGMA_UNROLL
        for(short p=0;p<BLOCK/16;p++) {
            NAXTile<half,1,2> v;
            int offset=kvbase+(j+16*p)*128+d*256+lane;
            v.frag_at(0,0)=*reinterpret_cast<const device metal::vec<half,8>*>(values+offset);
            v.frag_at(0,1)=*reinterpret_cast<const device metal::vec<half,8>*>(values+offset+256);
            Result::NAXFrag_t::mma(acc.frag_at(0,d),acc.frag_at(0,d+1),
                s.frag_at(0,p),metal::false_type{},v.frag_at(0,0),v.frag_at(0,1),metal::false_type{});
        }
    }
}
float2 inv = 1.0f/norm;
acc.template row_bin_op<MPMul>(inv);
acc.store(result+start,pitch);
