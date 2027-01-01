// t_row_store.cpp FILE: does row_store.h always give the rows of the file? Processor only, on a made-up table of 29 MB that it writes to FILE.
// A store that is far too small for what is asked, several chats at once, rows asked for ahead and never fetched, closing in the middle of reading, a file that became shorter.
#include "../../metalport/gguf/row_store.h"
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
static const size_t bytes=72, count=400000, at=192;
static std::vector<unsigned char> all(at+bytes*count);
static void write_table(const char * path) { FILE * f=fopen(path,"wb"); fwrite(all.data(),1,all.size(),f); fclose(f); }
static long chat(mp_rows * s, unsigned seed, int rounds, size_t largest) {
    std::mt19937 r(seed); long wrong=0;
    for (int k=0;k<rounds;++k) {
        const size_t n=1+r()%(k%40 ? 300 : largest), most=k%3 ? count : 60000; std::vector<int32_t> w(n), ahead(r()%200); std::vector<unsigned char> out(n*bytes);
        for (auto & x:ahead) x=int32_t(r()%most);
        mp_rows_ahead(s,ahead.data(),ahead.size());
        for (size_t i=0;i<n;++i) w[i]= i<ahead.size() && r()%2 ? ahead[i] : i && r()%9==0 ? w[i-1] : int32_t(r()%most);
        if (k%7==0) w[0]=0; if (k%7==1) w[0]=int32_t(count-1);
        if (mp_rows_get(s,w.data(),n,out.data())) ++wrong;
        for (size_t i=0;i<n;++i) wrong+=std::memcmp(&out[i*bytes],&all[at+size_t(w[i])*bytes],bytes)!=0;
    }
    return wrong;
}
int main(int argc,char ** argv) {
    if (argc<2) return 2; const char * path=argv[1]; char why[200]=""; std::mt19937 r(7); for (auto & x:all) x=(unsigned char)r(); write_table(path); long bad=0; mp_rows_stats t;
    for (int readers:{1,4,64}) for (size_t room:{size_t(1100),size_t(40000),size_t(500000)}) {
        mp_rows * s=mp_rows_open(path,at,bytes,count,room*90,readers,why,sizeof why); if (!s) { printf("FAILED to open: %s\n",why); return 1; }
        std::atomic<long> wrong{0}; std::vector<std::thread> chats; for (unsigned c=0;c<4;++c) chats.emplace_back([&,c] { wrong+=chat(s,100*c+unsigned(readers),150,9000); }); for (auto & c:chats) c.join();
        mp_rows_read_stats(s,&t); printf("%2d readers, room for %6zu rows, 4 chats: %llu rows asked for, %llu missing, %llu ahead, %llu failed, %ld wrong\n",readers,room,(unsigned long long)t.asked,(unsigned long long)t.missing,(unsigned long long)t.ahead,(unsigned long long)t.failed,wrong.load()); bad+=wrong+long(t.failed); mp_rows_close(s);
    }
    std::vector<int32_t> many(60000); for (auto & x:many) x=int32_t(r()%count); const auto began=std::chrono::steady_clock::now(); double longest=0;
    for (int k=0;k<60;++k) { mp_rows * s=mp_rows_open(path,at,bytes,count,100000*90,64,why,sizeof why); if (!s) { ++bad; break; } mp_rows_ahead(s,many.data(),k%5 ? many.size() : 0); if (k%2) usleep(300*k); const auto c=std::chrono::steady_clock::now(); mp_rows_close(s); longest=std::max(longest,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-c).count()); }
    printf("opened and closed 60 times while reading: %.0f ms, the longest close %.1f ms\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count(),longest);
    { mp_rows * s=mp_rows_open(path,at,bytes,count,40000*90,8,why,sizeof why); truncate(path,off_t(at+bytes*(count/2))); const int32_t there[]={5,77,int32_t(count/2-1)}, gone[]={5,int32_t(count-1)}, outside[]={-1}, over[]={int32_t(count)}; unsigned char out[3*bytes];
      const int a=mp_rows_get(s,gone,2,out), b=mp_rows_get(s,there,3,out), c=mp_rows_get(s,outside,1,out), d=mp_rows_get(s,over,1,out); const bool same=!std::memcmp(out,&all[at+5*bytes],bytes) && !std::memcmp(out+2*bytes,&all[at+(count/2-1)*bytes],bytes);
      write_table(path); const int e=mp_rows_get(s,gone,2,out); const bool back=!std::memcmp(out+bytes,&all[at+(count-1)*bytes],bytes);
      const bool good=a==-1 && b==0 && same && c==-1 && d==-1 && e==0 && back; printf("a shorter file is an error and not wrong numbers, and a later try works: %s\n",good?"yes":"NO"); bad+=!good; mp_rows_close(s); }
    mp_rows * s=mp_rows_open(path,at,bytes,count+1,40000*90,8,why,sizeof why); printf("a table longer than the file is refused: %s (%s)\n",s?"NO":"yes",why); bad+=s!=nullptr;
    puts(bad?"FAILED":"PASSED"); return bad!=0;
}
