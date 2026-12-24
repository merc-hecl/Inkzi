#ifdef _WIN32
#define INKZI_EXPORT __declspec(dllexport)
#else
#define INKZI_EXPORT __attribute__((visibility("default")))
#endif
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
using namespace std;
using Tokens = vector<int>;
int dirs[3][3]={{5,4,3},{6,-1,2},{7,0,1}};
void walk(Tokens& t,int x,int y){
    int n=max(abs(x),abs(y)),sx=x>0?1:-1,sy=y>0?1:-1;
    int a=0,b=0;
    for(int i=1;i<=n;i++){
        int u=(2*i*abs(x)+n-1)/(2*n),v=(2*i*abs(y)+n-1)/(2*n);
        t.push_back(dirs[(u-a)*sx+1][(v-b)*sy+1]);a=u;b=v;
    }
}

static unsigned short ranks[2048][2048];
extern "C" INKZI_EXPORT void setup(const int* rules,int count){
    memset(ranks,0,sizeof(ranks));
    for(int i=0;i<count;i++) ranks[rules[i*2]][rules[2*i+1]]=11+i;
}
using Id=uint16_t;
static void merge_span(int *a,int n,vector<Id>&dst){
    if(n==0)return;
    while(n>1){
        int best=2049,at=-1;
        for(int k=1;k<n;k++){
            int b=ranks[a[k-1]][a[k]];
            if(b&&b<best){best=b;at=k;}
        }
        if(at<0)break;
        a[at-1]=best;
        memmove(a+at,a+at+1,(n-at-1)*sizeof(int));
        n--;
    }
    dst.insert(dst.end(),a,a+n);
}
extern "C" INKZI_EXPORT int batch(int n,const float *xy,const int64_t *so,const int64_t *ro,const int32_t *indices,int slots,const float *shift,const float *mat,Id *data,Id *lengths,int capacity,int threads){
    vector<vector<Id>> res(n);
    int bad=0;
    #pragma omp parallel for num_threads(threads) schedule(dynamic,32) reduction(+:bad)
    for(int i=0;i<n;i++){
        int x=0,y=0,strokes=0;
        Tokens steps;
        auto& dst=res[i];
        const auto *m=mat+i*6;
        for(int j=i*slots;j<(i+1)*slots&&indices[j]>=0;j++){
            int r=indices[j];
            double offset=shift?shift[j]:0.;
            for(int s=ro[r];s<ro[r+1];s++){
                strokes++;
                for(int64_t k=so[s];k<so[s+1];k++){
                    double a=xy[2*k]+offset,b=xy[2*k+1];
                    int u=nearbyint((a*m[0]+b*m[1]+m[4])*48),v=nearbyint((a*m[2]+b*m[3]+m[5])*48);
                    walk(steps,u-x,v-y);
                    if(k==so[s])steps.push_back(8);
                    x=u;y=v;
                }
                steps.push_back(9);
            }
        }
        steps.push_back(10);
        int start=0;
        for(int k=0;k<int(steps.size());k++)if(steps[k]>=8){
            merge_span(steps.data()+start,k-start,dst);
            dst.push_back(steps[k]);start=k+1;
        }
        if(dst.size()>65535) bad++;
        lengths[i]=int(dst.size());
        if(!strokes||count(dst.begin(),dst.end(),8)!=strokes||count(dst.begin(),dst.end(),9)!=strokes||dst.back()!=10)bad++;
    }
    int off=0;
    for(auto& dst:res){
        if(off+dst.size()>size_t(capacity))return -1;
        memcpy(data+off,dst.data(),dst.size()*2);
        off+=dst.size();
    }
    return bad?-2:off;
}
