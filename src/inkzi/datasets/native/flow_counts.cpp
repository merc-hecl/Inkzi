#ifdef _WIN32
#define INKZI_EXPORT __declspec(dllexport)
#else
#define INKZI_EXPORT __attribute__((visibility("default")))
#endif
#include <cstdint>
#include <algorithm>
#include <vector>
#include <unordered_map>
using Key=uint64_t;
static std::vector<int> pairs(1<<20),bins(1<<23);
static std::unordered_map<Key,int> exact;
inline unsigned bin(Key x){return unsigned((x*11400714819323198485ull)>>(64-23));}
extern "C" INKZI_EXPORT void tally(const uint16_t* t,int n,int threshold){
    for(int i=1;i<n;i++){
        if(t[i-1]==0)continue;
        Key pair=(t[i-1]<<10)+t[i];
        if(!threshold)++pairs[pair];
        if(i<2||t[i-2]==0)continue;
        Key tri=(1ull<<30)+(Key(t[i-2])<<20)+pair;
        if(!threshold)++bins[bin(tri)];
        else if(bins[bin(tri)]*2>=threshold)++exact[tri];
        if(i<3||t[i-3]==0)continue;
        Key four=(1ull<<40)+(Key(t[i-3])<<30)+tri-(1ull<<30);
        if(!threshold)++bins[bin(four)];
        else if(bins[bin(four)]*3>=threshold)++exact[four];
    }
}
extern "C" INKZI_EXPORT int cutoff(){
    auto v=pairs;
    std::nth_element(v.begin(),v.begin()+1052,v.end(),std::greater<int>());
    int floor=v[1052];
    for(int i=0;i<int(pairs.size());i++)if(pairs[i]>=floor)exact[(1ull<<20)+i]=pairs[i];
    return floor;
}
extern "C" INKZI_EXPORT int emit(int64_t *out){
    int i=0;
    if(out)for(auto kv:exact){out[i++]=kv.first;out[i++]=kv.second;}
    return int(exact.size());
}
