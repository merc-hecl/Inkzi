#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using U=uint32_t;
using T=uint16_t;
constexpr int W=2048,split=124;
constexpr T dead=65535;
bool moveid(int a){return a>=11||a<8;}
U key(U x,U y){return x*W+y;}
vector<U> countv(W*W);
vector<pair<int,int>> rules;
ofstream report("merges.csv");
double t0;
void record(U token,U a,U b,U support){
    rules.emplace_back(a,b);
    report<<token<<","<<a<<","<<b<<","<<support<<"\n";
    if(token%25==0||token==2047){
        report.flush();
        cout<<"merge "<<token<<"  ("<<a<<","<<b<<")  count "<<support<<"  seconds "<<omp_get_wtime()-t0<<endl;
    }
}
int main(int argc,char** argv){
    t0=omp_get_wtime();
    report<<"id,left,right,count\n";
    if(argc<3)throw runtime_error("expected threads and step files");
    const int threads=stoi(argv[1]);
    omp_set_num_threads(threads);
    vector<vector<uint8_t>> parts;
    uint64_t total=0;
    for(int i=2;i<argc;i++){
        ifstream in(argv[i],ios::binary);
        if(!in)throw runtime_error(argv[i]);
        while(in.peek()!=EOF){
            auto &v=parts.emplace_back(4000000);
            in.read((char*)v.data(),v.size());
            v.resize(in.gcount());total+=v.size();
            while(!v.empty()&&v.back()!=10&&in.peek()!=EOF){v.push_back(in.get());total++;}
            if(v.empty()||v.back()!=10)throw runtime_error("row");
        }
    }
    cout<<"input "<<total<<endl;
    int previous=-1;
    vector<array<U,split*split>> sums(threads);
    for(int k=11;k<=split;k++){
        for(auto& v:sums)v.fill(0);
        #pragma omp parallel for schedule(dynamic,2)
        for(int part=0;part<(int)parts.size();part++){
            auto &v=parts[part];auto& c=sums[omp_get_thread_num()];
            int last=10,m=0;
            for(int x:v){
                if(last*split+x==previous){

                    if(m>=2){c[v[m-2]*split+last]--;c[v[m-2]*split+k-1]++;}
                    v[m-1]=last=k-1;
                }else{
                    c[last*split+x]++;
                    v[m++]=last=x;
                }
            }
            v.resize(m);
        }
        U best=0,p=0;
        for(int x=0;x<k;x++)if(moveid(x))for(int y=0;y<k;y++)if(moveid(y)){
            U n=0;
            for(auto& c:sums)n+=c[x*split+y];
            countv[key(x,y)]=n;
            if(n>best){best=n;p=x*split+y;}
        }
        if(k<split){record(k,p/split,p%split,best);previous=p;}
    }
    size_t alive=0;
    for(auto& v:parts)alive+=v.size();
    cout<<"compacted "<<alive<<endl;
    if(alive>=INT_MAX)throw runtime_error("index");
    vector<T> s;s.reserve(alive);
    for(auto& v:parts){s.insert(s.end(),v.begin(),v.end());vector<uint8_t>().swap(v);}
    int n=s.size();
    vector<vector<U>> where(W*W);
    for(U q=0;q<countv.size();q++)if(countv[q])where[q].reserve(countv[q]);
    for(int i=0;i+1<n;i++)if(moveid(s[i])&&moveid(s[i+1]))where[key(s[i],s[i+1])].push_back(i);
    auto right=[&](int i){do{i++;}while(i<n&&s[i]==dead);return i;};
    auto left=[&](int i){do{i--;}while(i>=0&&s[i]==dead);return i;};
    auto drop=[&](int i,int j){
        if(i<0||j>=n||!moveid(s[i])||!moveid(s[j]))return;
        auto &v=countv[key(s[i],s[j])];if(!v)throw runtime_error("count");v--;
    };
    auto add=[&](int i,int j){
        if(i<0||j>=n||!moveid(s[i])||!moveid(s[j]))return;
        auto q=key(s[i],s[j]);countv[q]++;where[q].push_back(i);
    };
    for(int k=split;k<W;k++){
        U q=0,best=0;
        for(int x=0;x<k;x++)for(int y=0;y<k;y++){
            U a=key(x,y);if(countv[a]>best){best=countv[a];q=a;}
        }
        if(!best)throw runtime_error("insufficient pairs");
        int x=q/W,y=q%W;
        record(k,x,y,best);
        auto positions=move(where[q]);
        if(x==y&&!is_sorted(positions.begin(),positions.end()))sort(positions.begin(),positions.end());
        for(int i:positions){
            if(s[i]!=x)continue;
            int j=right(i);
            if(j>=n||s[j]!=y)continue;
            int l=left(i),r=right(j);
            drop(l,i);drop(i,j);drop(j,r);
            s[i]=k;s[j]=dead;
            add(l,i);add(i,r);
        }
        if(countv[q])throw runtime_error("missed pair");
        if(k==split||k==400||k==1000){
            for(auto& a:where)vector<U>().swap(a);
            for(U a=0;a<countv.size();a++)if(countv[a])where[a].reserve(countv[a]);
            for(int i=0;i<n;){
                int j=right(i);
                if(j<n&&moveid(s[i])&&moveid(s[j]))where[key(s[i],s[j])].push_back(i);
                i=j;
            }
            for(U a=0;a<countv.size();a++)if(countv[a]!=where[a].size())throw runtime_error("recount");
        }
    }
    ofstream book("B48.txt");
    book<<"B 48 0 2048\n";
    for(auto [x,y]:rules)book<<"2 "<<x<<" "<<y<<"\n";
    ofstream out("fit.ink",ios::binary),lengths("fit.len",ios::binary);
    int len=0;
    for(T x:s)if(x!=dead){
        out.write((char*)&x,sizeof(x));len++;
        if(x==10){lengths.write((char*)&len,sizeof(len));len=0;}
    }
    if(len||!book||!out||!lengths)throw runtime_error("write");
    cout<<"done "<<rules.size()<<" "<<out.tellp()/2<<" "<<lengths.tellp()/4<<endl;
}
