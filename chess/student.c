// TinyChess: tiny specialist chess engine, built from scratch.
// Board: int8[64], a1=0 .. h8=63. Pieces +1..6 white P N B R Q K, negative black.
// Eval: material + PST + structure terms. Variants: hand, learned (INT8 weights.h), big (learned larger feature set, weights_big.h)
// Search: iterative deepening alpha-beta, TT, quiescence, NMP, LMR, MVV-LVA + killers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

typedef struct { int8_t b[64]; int side; int castle; int ep; int half; } Pos; // side 1 white -1 black; castle bits 1=K 2=Q 4=k 8=q
typedef struct { int from,to,promo,score; } Move;
static const int VAL[7]={0,100,320,330,500,900,0};
// PST from white perspective, index a1=0. Standard simplified tables (Tomasz Michniewski), written rank8..rank1 then flipped in init.
static const int PST_SRC[6][64]={
{0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10, 5,5,10,25,25,10,5,5, 0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5, 5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0},
{-50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40, -30,0,10,15,15,10,0,-30, -30,5,15,20,20,15,5,-30, -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30, -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50},
{-20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,10,10,5,0,-10, -10,5,5,10,10,5,5,-10, -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10, -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20},
{0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0},
{-20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,5,5,5,0,-10, -5,0,5,5,5,5,0,-5, 0,0,5,5,5,5,0,-5, -10,5,5,5,5,5,0,-10, -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20},
{-30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10, 20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20}};
static const int PST_K_EG_SRC[64]={-50,-40,-30,-20,-20,-30,-40,-50,-30,-20,-10,0,0,-10,-20,-30,-30,-10,20,30,30,20,-10,-30,-30,-10,30,40,40,30,-10,-30,-30,-10,30,40,40,30,-10,-30,-30,-10,20,30,30,20,-10,-30,-30,-30,0,0,0,0,-30,-30,-50,-30,-30,-30,-30,-30,-30,-50};
static int PST[6][64], PSTKEG[64];
static void init_pst(){for(int p=0;p<6;p++)for(int i=0;i<64;i++){int r=i/8,f=i%8;PST[p][i]=PST_SRC[p][(7-r)*8+f];}for(int i=0;i<64;i++){int r=i/8,f=i%8;PSTKEG[i]=PST_K_EG_SRC[(7-r)*8+f];}}

#include "weights.h"      // learned INT8: LW[NF] int8, LSCALE float; feature order shared with tune.py
#include "weights_big.h"  // big learned: BW[NBF] int8, BSCALE

static int variant=0; //0 hand 1 learned 2 big
static uint64_t rng_state=88172645463325252ULL;
static uint64_t xr(){rng_state^=rng_state<<13;rng_state^=rng_state>>7;rng_state^=rng_state<<17;return rng_state;}

static int parse_fen(Pos*p,const char*fen){
 memset(p,0,sizeof(*p));p->ep=-1;p->side=1;
 int r=7,f=0;const char*s=fen;
 for(;*s&&*s!=' ';s++){char c=*s;if(c=='/'){r--;f=0;}else if(c>='1'&&c<='8')f+=c-'0';
  else{int pc=0;switch(c|32){case 'p':pc=1;break;case 'n':pc=2;break;case 'b':pc=3;break;case 'r':pc=4;break;case 'q':pc=5;break;case 'k':pc=6;break;}
   if(c>='a'&&c<='z')pc=-pc;p->b[r*8+f]=pc;f++;}}
 s++; if(*s=='b')p->side=-1; s+=2;
 for(;*s&&*s!=' ';s++){if(*s=='K')p->castle|=1;if(*s=='Q')p->castle|=2;if(*s=='k')p->castle|=4;if(*s=='q')p->castle|=8;}
 s++; if(*s!='-')p->ep=(s[1]-'1')*8+(s[0]-'a');
 return 1;
}
static void to_fen(Pos*p,char*out){
 char*o=out;const char*pc=" pnbrqk";
 for(int r=7;r>=0;r--){int e=0;for(int f=0;f<8;f++){int v=p->b[r*8+f];if(!v)e++;else{if(e){*o++='0'+e;e=0;}*o++=v>0?(pc[v]-32):pc[-v];}}if(e)*o++='0'+e;if(r)*o++='/';}
 o+=sprintf(o," %c ",p->side>0?'w':'b');
 if(!p->castle)*o++='-';else{if(p->castle&1)*o++='K';if(p->castle&2)*o++='Q';if(p->castle&4)*o++='k';if(p->castle&8)*o++='q';}
 if(p->ep<0)o+=sprintf(o," - 0 1");else o+=sprintf(o," %c%d 0 1",'a'+p->ep%8,p->ep/8+1);
 *o=0;
}
static int attacked(Pos*p,int sq,int by){ // by=+1 white attacks sq?
 int r=sq/8,f=sq%8;
 // pawns: white pawn attacks from r-1, black from r+1
 int pr=r-by; if(pr>=0&&pr<8)for(int df=-1;df<=1;df+=2){int pf=f+df;if(pf>=0&&pf<8&&p->b[pr*8+pf]==by*1)return 1;}
 static const int kn[8][2]={{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
 for(int i=0;i<8;i++){int rr=r+kn[i][0],ff=f+kn[i][1];if(rr>=0&&rr<8&&ff>=0&&ff<8&&p->b[rr*8+ff]==by*2)return 1;}
 for(int dr=-1;dr<=1;dr++)for(int df=-1;df<=1;df++){if(!dr&&!df)continue;int rr=r+dr,ff=f+df;if(rr>=0&&rr<8&&ff>=0&&ff<8&&p->b[rr*8+ff]==by*6)return 1;}
 static const int diag[4][2]={{1,1},{1,-1},{-1,1},{-1,-1}}, orth[4][2]={{1,0},{-1,0},{0,1},{0,-1}};
 for(int i=0;i<4;i++){int rr=r,ff=f;while(1){rr+=diag[i][0];ff+=diag[i][1];if(rr<0||rr>7||ff<0||ff>7)break;int v=p->b[rr*8+ff];if(v){if(v==by*3||v==by*5)return 1;break;}}}
 for(int i=0;i<4;i++){int rr=r,ff=f;while(1){rr+=orth[i][0];ff+=orth[i][1];if(rr<0||rr>7||ff<0||ff>7)break;int v=p->b[rr*8+ff];if(v){if(v==by*4||v==by*5)return 1;break;}}}
 return 0;
}
static int king_sq(Pos*p,int side){for(int i=0;i<64;i++)if(p->b[i]==side*6)return i;return -1;}
static int in_check(Pos*p,int side){return attacked(p,king_sq(p,side),-side);}

static int gen_pseudo(Pos*p,Move*mv,int captures_only){
 int n=0,side=p->side;
 for(int i=0;i<64;i++){int v=p->b[i];if(!v||(v>0)!=(side>0))continue;int pc=abs(v),r=i/8,f=i%8;
  if(pc==1){int dir=side, sr=side>0?1:6, pr=side>0?7:0;
   int one=i+8*dir;
   if(one>=0&&one<64&&!p->b[one]&&!captures_only){
     if(one/8==pr){for(int prm=5;prm>=2;prm--)mv[n++]=(Move){i,one,prm,0};}
     else{mv[n++]=(Move){i,one,0,0};
       int two=i+16*dir; if(r==sr&&!p->b[two])mv[n++]=(Move){i,two,0,0};}}
   for(int df=-1;df<=1;df+=2){int ff=f+df;if(ff<0||ff>7)continue;int to=i+8*dir+df;if(to<0||to>63)continue;
     int t=p->b[to];
     if((t&&(t>0)!=(side>0))||to==p->ep){
       if(to/8==pr){for(int prm=5;prm>=2;prm--)mv[n++]=(Move){i,to,prm,0};}
       else mv[n++]=(Move){i,to,0,0};}}
  } else if(pc==2||pc==6){
   static const int kn[8][2]={{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
   for(int k=0;k<(pc==2?8:9);k++){int rr,ff;
     if(pc==2){rr=r+kn[k][0];ff=f+kn[k][1];}else{rr=r+(k/3)-1;ff=f+(k%3)-1;if(k==4)continue;}
     if(rr<0||rr>7||ff<0||ff>7)continue;int to=rr*8+ff,t=p->b[to];
     if(t&&(t>0)==(side>0))continue; if(captures_only&&!t)continue;
     mv[n++]=(Move){i,to,0,0};}
   if(pc==6&&!captures_only){
     if(side>0&&i==4){ if((p->castle&1)&&!p->b[5]&&!p->b[6]&&p->b[7]==4&&!attacked(p,4,-1)&&!attacked(p,5,-1)&&!attacked(p,6,-1))mv[n++]=(Move){4,6,0,0};
       if((p->castle&2)&&!p->b[3]&&!p->b[2]&&!p->b[1]&&p->b[0]==4&&!attacked(p,4,-1)&&!attacked(p,3,-1)&&!attacked(p,2,-1))mv[n++]=(Move){4,2,0,0};}
     if(side<0&&i==60){ if((p->castle&4)&&!p->b[61]&&!p->b[62]&&p->b[63]==-4&&!attacked(p,60,1)&&!attacked(p,61,1)&&!attacked(p,62,1))mv[n++]=(Move){60,62,0,0};
       if((p->castle&8)&&!p->b[59]&&!p->b[58]&&!p->b[57]&&p->b[56]==-4&&!attacked(p,60,1)&&!attacked(p,59,1)&&!attacked(p,58,1))mv[n++]=(Move){60,58,0,0};}}
  } else {
   static const int diag[4][2]={{1,1},{1,-1},{-1,1},{-1,-1}}, orth[4][2]={{1,0},{-1,0},{0,1},{0,-1}};
   for(int d=0;d<8;d++){int dr,df;
     if(pc==3){if(d>=4)break;dr=diag[d][0];df=diag[d][1];}
     else if(pc==4){if(d>=4)break;dr=orth[d][0];df=orth[d][1];}
     else{if(d<4){dr=diag[d][0];df=diag[d][1];}else{dr=orth[d-4][0];df=orth[d-4][1];}}
     int rr=r,ff=f;while(1){rr+=dr;ff+=df;if(rr<0||rr>7||ff<0||ff>7)break;int to=rr*8+ff,t=p->b[to];
       if(t&&(t>0)==(side>0))break;
       if(!captures_only||t)mv[n++]=(Move){i,to,0,0};
       if(t)break;}}
  }}
 return n;
}
static void make_move(Pos*p,Move m){
 int v=p->b[m.from],side=p->side;
 p->half++;
 if(abs(v)==1||p->b[m.to])p->half=0;
 if(abs(v)==1&&m.to==p->ep&&!p->b[m.to])p->b[m.to-8*side]=0; // ep capture
 p->b[m.to]=m.promo?side*m.promo:v; p->b[m.from]=0;
 if(abs(v)==6&&abs(m.to-m.from)==2){ // castle
   if(m.to==6){p->b[5]=p->b[7];p->b[7]=0;} if(m.to==2){p->b[3]=p->b[0];p->b[0]=0;}
   if(m.to==62){p->b[61]=p->b[63];p->b[63]=0;} if(m.to==58){p->b[59]=p->b[56];p->b[56]=0;}}
 if(m.from==4)p->castle&=~3; if(m.from==60)p->castle&=~12;
 if(m.from==7||m.to==7)p->castle&=~1; if(m.from==0||m.to==0)p->castle&=~2;
 if(m.from==63||m.to==63)p->castle&=~4; if(m.from==56||m.to==56)p->castle&=~8;
 p->ep=(abs(v)==1&&abs(m.to-m.from)==16)?(m.from+m.to)/2:-1;
 p->side=-side;
}
static int gen_legal(Pos*p,Move*mv,int cap_only){
 Move tmp[256];int n=gen_pseudo(p,tmp,cap_only),m=0;
 for(int i=0;i<n;i++){Pos q=*p;make_move(&q,tmp[i]);if(!in_check(&q,p->side))mv[m++]=tmp[i];}
 return m;
}
static uint64_t perft(Pos*p,int depth){
 if(depth==0)return 1;Move mv[256];int n=gen_legal(p,mv,0);uint64_t nodes=0;
 for(int i=0;i<n;i++){Pos q=*p;make_move(&q,mv[i]);nodes+=perft(&q,depth-1);}
 return nodes;
}
// ---- evaluation ----
static int phase_of(Pos*p){int ph=0;for(int i=0;i<64;i++){int pc=abs(p->b[i]);if(pc==2||pc==3)ph+=1;else if(pc==4)ph+=2;else if(pc==5)ph+=4;}return ph>24?24:ph;}
static int mobility(Pos*p,int side){Pos q=*p;q.side=side;Move mv[256];return gen_pseudo(&q,mv,0);}
static int eval_hand(Pos*p){
 int score=0,ph=phase_of(p);
 int bishops[2]={0,0};
 int pawn_file[2][8]={{0},{0}};
 for(int i=0;i<64;i++){int v=p->b[i];if(v==1)pawn_file[0][i%8]++;if(v==-1)pawn_file[1][i%8]++;}
 for(int i=0;i<64;i++){int v=p->b[i];if(!v)continue;int pc=abs(v),side=v>0?1:-1;
  int sq=side>0?i:((7-i/8)*8+i%8);
  int val=VAL[pc]+PST[pc-1][sq];
  if(pc==6)val=VAL[6]+(PST[5][sq]*ph+PSTKEG[sq]*(24-ph))/24;
  if(pc==3)bishops[side>0?0:1]++;
  if(pc==1){int f=i%8,r=i/8,si=side>0?0:1;
    if(pawn_file[si][f]>1)val-=12;
    if((f==0||!pawn_file[si][f-1])&&(f==7||!pawn_file[si][f+1]))val-=10;
    // passed pawn: no enemy pawn ahead on same/adjacent files
    int passed=1;for(int rr=r+side;rr>=0&&rr<8;rr+=side)for(int ff=f-1;ff<=f+1;ff++){if(ff<0||ff>7)continue;if(p->b[rr*8+ff]==-side)passed=0;}
    if(passed){int adv=side>0?r:7-r;val+=adv*adv*2;}
  }
  if(pc==4){int f=i%8;if(!pawn_file[0][f]&&!pawn_file[1][f])val+=15;else if(!pawn_file[side>0?0:1][f])val+=8;}
  score+=side*val;
 }
 if(bishops[0]>=2)score+=30; if(bishops[1]>=2)score-=30;
 score+=2*(mobility(p,1)-mobility(p,-1));
 // king shelter
 for(int s=0;s<2;s++){int side=s?-1:1,ks=king_sq(p,side),kf=ks%8,kr=ks/8,sh=0;
  for(int df=-1;df<=1;df++){int ff=kf+df,rr=kr+side;if(ff>=0&&ff<8&&rr>=0&&rr<8&&p->b[rr*8+ff]==side)sh++;}
  score+=side*sh*8*(ph>8?1:0);}
 return p->side*score;
}
// feature extraction shared with tune.py
// NF features: 6*64 piece-square counts (white minus black, black mirrored) + 10 structure
#define NF (6*64+10)
static void features(Pos*p,float*x){
 memset(x,0,sizeof(float)*NF);
 int bishops[2]={0,0};int pawn_file[2][8]={{0},{0}};
 for(int i=0;i<64;i++){int v=p->b[i];if(v==1)pawn_file[0][i%8]++;if(v==-1)pawn_file[1][i%8]++;}
 for(int i=0;i<64;i++){int v=p->b[i];if(!v)continue;int pc=abs(v),side=v>0?1:-1;
  int sq=side>0?i:((7-i/8)*8+i%8);
  x[(pc-1)*64+sq]+=side;
  if(pc==3)bishops[side>0?0:1]++;
  if(pc==1){int f=i%8,r=i/8,si=side>0?0:1;
    if(pawn_file[si][f]>1)x[384+0]-=side;
    if((f==0||!pawn_file[si][f-1])&&(f==7||!pawn_file[si][f+1]))x[384+1]-=side;
    int passed=1;for(int rr=r+side;rr>=0&&rr<8;rr+=side)for(int ff=f-1;ff<=f+1;ff++){if(ff<0||ff>7)continue;if(p->b[rr*8+ff]==-side)passed=0;}
    if(passed){int adv=side>0?r:7-r;x[384+2]+=side*adv*adv/10.0f;}
  }
  if(pc==4){int f=i%8;if(!pawn_file[0][f]&&!pawn_file[1][f])x[384+3]+=side;else if(!pawn_file[side>0?0:1][f])x[384+4]+=side;}
 }
 if(bishops[0]>=2)x[384+5]+=1; if(bishops[1]>=2)x[384+5]-=1;
 x[384+6]=(mobility(p,1)-mobility(p,-1))/10.0f;
 x[384+7]=phase_of(p)/24.0f;
 // king shelter diff
 int shd=0;for(int s=0;s<2;s++){int side=s?-1:1,ks=king_sq(p,side),kf=ks%8,kr=ks/8,sh=0;
  for(int df=-1;df<=1;df++){int ff=kf+df,rr=kr+side;if(ff>=0&&ff<8&&rr>=0&&rr<8&&p->b[rr*8+ff]==side)sh++;}
  shd+=side*sh;}
 x[384+8]=shd;
 x[384+9]=1.0f; // bias (should stay ~0)
}
// big variant: NF + pairwise-ish extra: piece-square for mg/eg split (x phase, x 1-phase) for king+pawn+queen, mobility per piece type, attacked squares
#define NBF (NF + 3*64 + 8)
static void features_big(Pos*p,float*x){
 features(p,x);memset(x+NF,0,sizeof(float)*(NBF-NF));
 float ph=phase_of(p)/24.0f;
 for(int i=0;i<64;i++){int v=p->b[i];if(!v)continue;int pc=abs(v),side=v>0?1:-1;
  int sq=side>0?i:((7-i/8)*8+i%8);
  if(pc==1)x[NF+sq]+=side*(1-ph);
  if(pc==5)x[NF+64+sq]+=side*ph;
  if(pc==6)x[NF+128+sq]+=side*(1-ph);
 }
 // mobility by piece type (pseudo moves of each type, diff/10)
 for(int side=-1;side<=1;side+=2){Pos q=*p;q.side=side;Move mv[256];int n=gen_pseudo(&q,mv,0);
  for(int i=0;i<n;i++){int pc=abs(p->b[mv[i].from]);if(pc>=2&&pc<=5)x[NF+192+(pc-2)]+=side/10.0f;}}
 // attacked-by counts
 int att[2]={0,0};for(int i=0;i<64;i++){if(attacked(p,i,1))att[0]++;if(attacked(p,i,-1))att[1]++;}
 x[NF+196]=(att[0]-att[1])/10.0f;
 x[NF+197]=ph;
}
static int eval_learned(Pos*p){
 float x[NBF];double s=0;
 if(variant==1){features(p,x);for(int i=0;i<NF;i++)s+=x[i]*LW[i];s*=LSCALE;}
 else{features_big(p,x);for(int i=0;i<NBF;i++)s+=x[i]*BW[i];s*=BSCALE;}
 return p->side*(int)s;
}
static int evaluate(Pos*p){return variant==0?eval_hand(p):eval_learned(p);}
// ---- search ----
#define INF 1000000
static long nodes;static double deadline_ms;static int stop_search;
static double now_ms(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
typedef struct{uint64_t key;int depth,score,flag;Move best;}TTe;
static TTe TT[1<<16];
static uint64_t zob[64][13],zside,zcastle[16],zep[8];
static void init_zob(){rng_state=1234567;for(int i=0;i<64;i++)for(int j=0;j<13;j++)zob[i][j]=xr();zside=xr();for(int i=0;i<16;i++)zcastle[i]=xr();for(int i=0;i<8;i++)zep[i]=xr();}
static uint64_t hash_pos(Pos*p){uint64_t h=0;for(int i=0;i<64;i++)if(p->b[i])h^=zob[i][p->b[i]+6];if(p->side<0)h^=zside;h^=zcastle[p->castle&15];if(p->ep>=0)h^=zep[p->ep%8];return h;}
static Move killers[64][2];
static int qsearch(Pos*p,int alpha,int beta,int ply){
 if((nodes&2047)==0&&now_ms()>deadline_ms)stop_search=1;
 if(stop_search)return alpha;
 nodes++;
 int stand=evaluate(p);
 if(stand>=beta)return beta;
 if(stand>alpha)alpha=stand;
 Move mv[256];int n=gen_legal(p,mv,1);
 // order MVV-LVA
 for(int i=0;i<n;i++){int t=abs(p->b[mv[i].to]);mv[i].score=VAL[t]*10-VAL[abs(p->b[mv[i].from])]/10+(mv[i].promo?900:0);}
 for(int i=0;i<n;i++){int best=i;for(int j=i+1;j<n;j++)if(mv[j].score>mv[best].score)best=j;Move tmp=mv[i];mv[i]=mv[best];mv[best]=tmp;
  if(stand+VAL[abs(p->b[mv[i].to])]+200<alpha&&!mv[i].promo)continue; // delta pruning
  Pos q=*p;make_move(&q,mv[i]);
  int sc=-qsearch(&q,-beta,-alpha,ply+1);
  if(stop_search)return alpha;
  if(sc>=beta)return beta;
  if(sc>alpha)alpha=sc;}
 return alpha;
}
static int search(Pos*p,int depth,int alpha,int beta,int ply,int allow_null){
 if((nodes&2047)==0&&now_ms()>deadline_ms)stop_search=1;
 if(stop_search)return alpha;
 if(ply>0&&p->half>=100)return 0;
 if(depth<=0)return qsearch(p,alpha,beta,ply);
 nodes++;
 int incheck=in_check(p,p->side);
 uint64_t h=hash_pos(p);TTe*tt=&TT[h&0xFFFF];
 Move ttmove={-1,-1,0,0};
 if(tt->key==h){ttmove=tt->best;
   if(ply>0&&tt->depth>=depth){int sc=tt->score;
     if(tt->flag==0)return sc;
     if(tt->flag==1&&sc>=beta)return sc;
     if(tt->flag==2&&sc<=alpha)return sc;}}
 // null move pruning
 if(allow_null&&!incheck&&depth>=3&&phase_of(p)>4){
   Pos q=*p;q.side=-q.side;q.ep=-1;q.half++;
   int sc=-search(&q,depth-3,-beta,-beta+1,ply+1,0);
   if(stop_search)return alpha;
   if(sc>=beta)return beta;}
 Move mv[256];int n=gen_legal(p,mv,0);
 if(n==0)return incheck?-100000+ply:0;
 for(int i=0;i<n;i++){int t=abs(p->b[mv[i].to]);
   mv[i].score=(mv[i].from==ttmove.from&&mv[i].to==ttmove.to)?1000000:
     t?100000+VAL[t]*10-VAL[abs(p->b[mv[i].from])]/10:
     (mv[i].promo?90000:0)+
     ((mv[i].from==killers[ply][0].from&&mv[i].to==killers[ply][0].to)?9000:
      (mv[i].from==killers[ply][1].from&&mv[i].to==killers[ply][1].to)?8000:0);}
 int best=-INF,flag=2;Move bestm=mv[0];
 for(int i=0;i<n;i++){int bi=i;for(int j=i+1;j<n;j++)if(mv[j].score>mv[bi].score)bi=j;Move tmp=mv[i];mv[i]=mv[bi];mv[bi]=tmp;
  Pos q=*p;make_move(&q,mv[i]);
  int sc;
  int iscap=p->b[mv[i].to]!=0||mv[i].promo;
  if(i==0)sc=-search(&q,depth-1,-beta,-alpha,ply+1,1);
  else{
    int red=(depth>=3&&i>=4&&!iscap&&!incheck)?1:0;
    sc=-search(&q,depth-1-red,-alpha-1,-alpha,ply+1,1);
    if(sc>alpha&&red)sc=-search(&q,depth-1,-alpha-1,-alpha,ply+1,1);
    if(sc>alpha&&sc<beta)sc=-search(&q,depth-1,-beta,-alpha,ply+1,1);
  }
  if(stop_search)return alpha;
  if(sc>best){best=sc;bestm=mv[i];}
  if(sc>alpha){alpha=sc;flag=0;}
  if(alpha>=beta){flag=1;
    if(!iscap&&ply<64){killers[ply][1]=killers[ply][0];killers[ply][0]=mv[i];}
    break;}
 }
 tt->key=h;tt->depth=depth;tt->score=best;tt->flag=flag;tt->best=bestm;
 return best;
}
static Move root_search(Pos*p,int ms,int*out_score,int*out_depth){
 Move mv[256];int n=gen_legal(p,mv,0);
 Move best=mv[0];int bestscore=-INF;
 deadline_ms=now_ms()+ms;stop_search=0;nodes=0;
 memset(killers,0,sizeof(killers));
 for(int depth=1;depth<=64;depth++){
   int alpha=-INF,beta=INF,curbest=-INF;Move curm=best;
   // order: previous best first
   for(int i=0;i<n;i++)mv[i].score=(mv[i].from==best.from&&mv[i].to==best.to&&mv[i].promo==best.promo)?1000000:(p->b[mv[i].to]?VAL[abs(p->b[mv[i].to])]:0);
   for(int i=0;i<n;i++){int bi=i;for(int j=i+1;j<n;j++)if(mv[j].score>mv[bi].score)bi=j;Move tmp=mv[i];mv[i]=mv[bi];mv[bi]=tmp;
     Pos q=*p;make_move(&q,mv[i]);
     int sc;
     if(i==0)sc=-search(&q,depth-1,-beta,-alpha,1,1);
     else{sc=-search(&q,depth-1,-alpha-1,-alpha,1,1);
       if(sc>alpha&&sc<beta)sc=-search(&q,depth-1,-beta,-alpha,1,1);}
     if(stop_search)break;
     if(sc>curbest){curbest=sc;curm=mv[i];}
     if(sc>alpha)alpha=sc;
   }
   if(stop_search&&depth>1)break;
   best=curm;bestscore=curbest;*out_depth=depth;
   if(now_ms()>deadline_ms)break;
   if(bestscore>99000)break;
 }
 *out_score=bestscore;
 return best;
}
// ---- zero-lookahead student: rich per-move features, teacher root scores, MLP argmax ----
// One forward evaluation per legal move at play time. No search tree, no opponent reply search.
// Feature computation looks at the position after the candidate move only (same sense as
// PST-no-search argmax over eval after move). Legal masking: argmax over gen_legal moves only,
// so illegal moves are impossible by construction.
#define NF_STU 44
static int attacks_sq(Pos*p,int from,int to){
 int v=p->b[from]; if(!v||from==to)return 0; int pc=abs(v),side=v>0?1:-1;
 int r=from/8,f=from%8,tr=to/8,tf=to%8,dr=tr-r,df=tf-f;
 if(pc==1)return dr==side&&(df==1||df==-1);
 if(pc==2)return (abs(dr)==1&&abs(df)==2)||(abs(dr)==2&&abs(df)==1);
 if(pc==6)return abs(dr)<=1&&abs(df)<=1;
 int diag=(abs(dr)==abs(df)), orth=(dr==0||df==0);
 if(pc==3&&!diag)return 0; if(pc==4&&!orth)return 0; if(pc==5&&!diag&&!orth)return 0;
 int sr=(dr>0)-(dr<0), sf=(df>0)-(df<0), rr=r+sr, ff=f+sf;
 while(rr!=tr||ff!=tf){ if(p->b[rr*8+ff])return 0; rr+=sr; ff+=sf; }
 return 1;
}
static int attackers_to(Pos*p,int sq,int by,int*cheapest,int*vals){
 int n=0,cheap=100000;
 for(int i=0;i<64;i++){int v=p->b[i]; if(!v||(v>0)!=(by>0))continue;
   if(attacks_sq(p,i,sq)){int val=abs(v)==6?10000:VAL[abs(v)]; if(vals)vals[n]=val; n++; if(val<cheap)cheap=val;}}
 if(cheapest)*cheapest=n?cheap:0;
 return n;
}
static int piece_attacks_count(Pos*p,int sq){
 int n=0; for(int i=0;i<64;i++) if(attacks_sq(p,i==sq?sq:sq,i)) n++; return n;
}
// threatened value of defender side pieces: attacked by enemy and (undefended or cheapest attacker < value)
static int threat_sum(Pos*p,int defender){
 int sum=0;
 for(int i=0;i<64;i++){int v=p->b[i]; if(!v||(v>0)!=(defender>0)||abs(v)==6)continue;
   int cheap=0; int na=attackers_to(p,i,-defender,&cheap,NULL);
   if(!na)continue;
   int nd=attackers_to(p,i,defender,NULL,NULL);
   if(!nd||cheap<VAL[abs(v)]) sum+=VAL[abs(v)];
 }
 return sum;
}
static int pinned_count(Pos*p,int defender,int attacker){
 int ks=king_sq(p,defender),cnt=0;
 for(int i=0;i<64;i++){int v=p->b[i]; if(!v||(v>0)!=(defender>0)||abs(v)==6)continue;
   p->b[i]=0; if(attacked(p,ks,attacker))cnt++; p->b[i]=v;}
 return cnt;
}
static int king_zone_attacked(Pos*p,int king_side,int attacker){
 int ks=king_sq(p,king_side),kr=ks/8,kf=ks%8,cnt=0;
 for(int dr=-1;dr<=1;dr++)for(int df=-1;df<=1;df++){int rr=kr+dr,ff=kf+df;
   if(rr<0||rr>7||ff<0||ff>7)continue; if(attacked(p,rr*8+ff,attacker))cnt++;}
 return cnt;
}
static int king_zone_attackers(Pos*p,int king_side,int attacker){
 int ks=king_sq(p,king_side),kr=ks/8,kf=ks%8,cnt=0;
 for(int i=0;i<64;i++){int v=p->b[i]; if(!v||(v>0)!=(attacker>0))continue;
   int hit=0;
   for(int dr=-1;dr<=1&&!hit;dr++)for(int df=-1;df<=1;df++){int rr=kr+dr,ff=kf+df;
     if(rr<0||rr>7||ff<0||ff>7)continue; if(attacks_sq(p,i,rr*8+ff)){hit=1;break;}}
   cnt+=hit;}
 return cnt;
}
static int shelter(Pos*p,int side){
 int ks=king_sq(p,side),kf=ks%8,kr=ks/8,sh=0;
 for(int df=-1;df<=1;df++){int ff=kf+df,rr=kr+side;
   if(ff>=0&&ff<8&&rr>=0&&rr<8&&p->b[rr*8+ff]==side)sh++;}
 return sh;
}
static int pawn_struct_score(Pos*p,int side){
 int pawn_file[8]={0};
 for(int i=0;i<64;i++) if(p->b[i]==side) pawn_file[i%8]++;
 int s=0;
 for(int i=0;i<64;i++){ if(p->b[i]!=side)continue; int f=i%8,r=i/8;
   if(pawn_file[f]>1)s-=12;
   if((f==0||!pawn_file[f-1])&&(f==7||!pawn_file[f+1]))s-=10;
   int passed=1; for(int rr=r+side;rr>=0&&rr<8;rr+=side)for(int ff=f-1;ff<=f+1;ff++){
     if(ff<0||ff>7)continue; if(p->b[rr*8+ff]==-side)passed=0;}
   if(passed){int adv=side>0?r:7-r; s+=adv*adv*2;}
 }
 return s;
}
static int pst_of(int pc,int sq,int side){
 int msq=side>0?sq:((7-sq/8)*8+sq%8);
 return PST[pc-1][msq];
}
// SEE-lite on target square after the capture has been made on q (side to recapture = q->side).
// gain0 = value captured by the original move. Alternating cheapest captures, xrays via board updates.
static int see_lite(Pos*p,Move m){
 int victim=abs(p->b[m.to]);
 int is_ep=(abs(p->b[m.from])==1&&m.to==p->ep&&!p->b[m.to]);
 if(!victim&&!is_ep) return 0;
 if(is_ep)victim=1;
 Pos q=*p; make_move(&q,m);
 int gains[32]; int ng=0;
 gains[ng++]=VAL[victim]+(m.promo?VAL[m.promo]-100:0);
 int on_sq_val=m.promo?VAL[m.promo]:VAL[abs(p->b[m.from])];
 int side=q.side; // side to recapture
 while(ng<30){
   // cheapest attacker of side to m.to
   int best_from=-1,best_val=100000;
   for(int i=0;i<64;i++){int v=q.b[i]; if(!v||(v>0)!=(side>0))continue;
     if(attacks_sq(&q,i,m.to)){int val=abs(v)==6?10000:VAL[abs(v)]; if(val<best_val){best_val=val;best_from=i;}}}
   if(best_from<0)break;
   gains[ng]=on_sq_val-gains[ng-1]; ng++;
   // make the recapture (no promo handling, rare)
   q.b[m.to]=q.b[best_from]; q.b[best_from]=0;
   on_sq_val=best_val>=10000?10000:best_val;
   side=-side;
   if(best_val>=10000)break; // king captured last, stop
 }
 while(--ng>0){ if(gains[ng-1]>-gains[ng]) gains[ng-1]=-gains[ng]; }
 return gains[0];
}
typedef struct{
 int mat_bal,phase,eval_before,in_check,nlegal;
 int threat_opp_before,threat_own_before,pinned_opp_before;
 int ez_before,eza_before,oz_before,shelter_before,mob_diff_before,pawn_diff_before;
 int attacked_valuable_before[64];
} Ctx;
static void make_ctx(Pos*p,Ctx*c){
 int side=p->side;
 c->mat_bal=0; for(int i=0;i<64;i++){int v=p->b[i]; if(v&&abs(v)!=6)c->mat_bal+=(v>0?1:-1)*VAL[abs(v)];}
 c->mat_bal*=side;
 c->phase=phase_of(p);
 variant=0; c->eval_before=eval_hand(p);
 c->in_check=in_check(p,side);
 Move mv[256]; c->nlegal=gen_legal(p,mv,0);
 c->threat_opp_before=threat_sum(p,-side);
 c->threat_own_before=threat_sum(p,side);
 c->pinned_opp_before=pinned_count(p,-side,side);
 c->ez_before=king_zone_attacked(p,-side,side);
 c->eza_before=king_zone_attackers(p,-side,side);
 c->oz_before=king_zone_attacked(p,side,-side);
 c->shelter_before=shelter(p,side);
 c->mob_diff_before=mobility(p,side)-mobility(p,-side);
 c->pawn_diff_before=pawn_struct_score(p,side)-pawn_struct_score(p,-side);
 for(int i=0;i<64;i++){int v=p->b[i];
   c->attacked_valuable_before[i]=(v&&(v>0)!=(side>0)&&abs(v)!=6&&VAL[abs(v)]>=320&&attacked(p,i,side))?1:0;}
}
// features for one legal move; also returns table index (piece-1)*64+mirrored to-square
static int move_features(Pos*p,Move m,Ctx*c,float*x){
 int side=p->side;
 int moving=abs(p->b[m.from]);
 int victim=abs(p->b[m.to]);
 int is_ep=(moving==1&&m.to==p->ep&&!p->b[m.to]);
 if(is_ep)victim=1;
 Pos q=*p; make_move(&q,m);
 variant=0; int eval_after=-eval_hand(&q); // mover perspective
 int mate=0,stale=0,gives_check=in_check(&q,-side);
 {Move rm[256]; int nr=gen_legal(&q,rm,0); if(nr==0){ if(gives_check)mate=1; else stale=1; }}
 int promo_gain=m.promo?VAL[m.promo]-100:0;
 int mat_delta=(victim?VAL[victim]:0)+promo_gain;
 int pst_delta=pst_of(m.promo?m.promo:moving,m.to,side)-pst_of(moving,m.from,side);
 if(victim){int vsq=is_ep?m.to-8*side:m.to; pst_delta+=pst_of(victim,vsq,-side);}
 int see=see_lite(p,m);
 int cheap_opp=0,cheap_own=0;
 int n_opp_att=attackers_to(&q,m.to,-side,&cheap_opp,NULL);
 int n_own_def=attackers_to(&q,m.to,side,&cheap_own,NULL);
 int moved_val=m.promo?VAL[m.promo]:(moving==6?0:VAL[moving]);
 int hanging_risk=0;
 if(n_opp_att&&moving!=6){
   if(!n_own_def)hanging_risk=moved_val;
   else if(cheap_opp<moved_val)hanging_risk=moved_val-cheap_opp;
 }
 // was the moving piece hanging on its from square?
 int cheap_before=0; int n_att_before=attackers_to(p,m.from,-side,&cheap_before,NULL);
 int n_def_before=attackers_to(p,m.from,side,NULL,NULL);
 int escape_risk=0;
 if(n_att_before&&moving!=6){
   int mv_val=VAL[moving];
   if(!n_def_before)escape_risk=mv_val;
   else if(cheap_before<mv_val)escape_risk=mv_val-cheap_before;
 }
 int captures_undef=0;
 if(victim){int vsq=is_ep?m.to-8*side:m.to;
   if(!attackers_to(p,vsq,-side,NULL,NULL))captures_undef=VAL[victim];}
 // attacks by moved piece after move: fork / valuable targets
 int fork_sum=0,max_att=0,n_valuable=0,discovered_check=0;
 int eks=king_sq(&q,-side);
 for(int i=0;i<64;i++){int v=q.b[i]; if(!v||(v>0)==(side>0))continue;
   if(attacks_sq(&q,m.to,i)){
     int val=abs(v)==6?900:VAL[abs(v)];
     if(val>max_att)max_att=val;
     if(val>=320){n_valuable++; fork_sum+=val;}
   }}
 if(n_valuable<2)fork_sum=0;
 if(gives_check&&!attacks_sq(&q,m.to,eks))discovered_check=1;
 // discovered attack value: valuable enemy newly attacked by us, not by moved piece itself
 int disc_val=0;
 for(int i=0;i<64;i++){int v=q.b[i]; if(!v||(v>0)==(side>0)||abs(v)==6||VAL[abs(v)]<320)continue;
   if(c->attacked_valuable_before[i])continue;
   if(attacks_sq(&q,m.to,i))continue;
   if(attacked(&q,i,side))disc_val+=VAL[abs(v)];
 }
 if(disc_val>900)disc_val=900;
 int threat_opp_after=threat_sum(&q,-side);
 int threat_own_after=threat_sum(&q,side);
 int pinned_after=pinned_count(&q,-side,side);
 int ez_after=king_zone_attacked(&q,-side,side);
 int eza_after=king_zone_attackers(&q,-side,side);
 int oz_after=king_zone_attacked(&q,side,-side);
 int shelter_after=shelter(&q,side);
 int mob_diff_after=mobility(&q,side)-mobility(&q,-side);
 int pawn_diff_after=pawn_struct_score(&q,side)-pawn_struct_score(&q,-side);
 int passed_adv=0;
 if(moving==1){int f=m.to%8,r=m.to/8,passed=1;
   for(int rr=r+side;rr>=0&&rr<8;rr+=side)for(int ff=f-1;ff<=f+1;ff++){
     if(ff<0||ff>7)continue; if(q.b[rr*8+ff]==-side)passed=0;}
   if(passed)passed_adv=side>0?r:7-r;}
 int tf=m.to%8,tr=m.to/8;
 float centrality=((3.5f-fabsf(tf-3.5f))+(3.5f-fabsf(tr-3.5f)))/7.0f;
 int eks_r=eks/8,eks_f=eks%8;
 float dist_ek=1.0f-(abs(tr-eks_r)+abs(tf-eks_f))/14.0f;
 x[0]=c->mat_bal/1000.0f;
 x[1]=c->phase/24.0f;
 x[2]=c->eval_before/600.0f;
 x[3]=(float)c->in_check;
 x[4]=c->nlegal/40.0f;
 x[5]=(moving==6?0.5f:VAL[moving]/900.0f);
 x[6]=(moving==2||moving==3)?1.0f:0.0f;
 x[7]=(moving==4||moving==5)?1.0f:0.0f;
 x[8]=(moving==6)?1.0f:0.0f;
 x[9]=victim?VAL[victim]/900.0f:0.0f;
 x[10]=mat_delta/900.0f;
 x[11]=pst_delta/100.0f;
 x[12]=(eval_after-c->eval_before)/300.0f;
 x[13]=eval_after/600.0f;
 x[14]=promo_gain/800.0f;
 x[15]=(moving==6&&abs(m.to-m.from)==2)?1.0f:0.0f;
 x[16]=(is_ep||(moving==1&&abs(m.to-m.from)==16))?1.0f:0.0f;
 x[17]=(float)gives_check;
 x[18]=(float)mate;
 x[19]=(float)discovered_check;
 x[20]=(float)stale;
 x[21]=see/900.0f;
 x[22]=hanging_risk/900.0f;
 x[23]=(n_own_def>3?3:n_own_def)/3.0f;
 x[24]=(n_opp_att>3?3:n_opp_att)/3.0f;
 x[25]=escape_risk/900.0f;
 x[26]=captures_undef/900.0f;
 x[27]=fork_sum/1800.0f;
 x[28]=max_att/900.0f;
 x[29]=(n_valuable>4?4:n_valuable)/4.0f;
 x[30]=(threat_opp_after-c->threat_opp_before)/1800.0f;
 x[31]=(c->threat_own_before-threat_own_after)/1800.0f;
 x[32]=(pinned_after-c->pinned_opp_before)/2.0f;
 x[33]=disc_val/900.0f;
 x[34]=(ez_after-c->ez_before)/9.0f;
 x[35]=(eza_after-c->eza_before)/4.0f;
 x[36]=(shelter_after-c->shelter_before)/3.0f;
 x[37]=(oz_after-c->oz_before)/9.0f;
 x[38]=(mob_diff_after-c->mob_diff_before)/20.0f;
 x[39]=piece_attacks_count(&q,m.to)/14.0f;
 x[40]=(pawn_diff_after-c->pawn_diff_before)/100.0f;
 x[41]=passed_adv/7.0f;
 x[42]=centrality;
 x[43]=dist_ek;
 int msq=side>0?m.to:((7-m.to/8)*8+m.to%8);
 return (moving-1)*64+msq;
}
// teacher root scores at fixed depth. First move full window; later moves searched with
// beta cap at best_so_far-400cp (Hex candidate trick): scores within 400cp of best are exact,
// worse moves get a capped upper-bound score, which is enough for soft targets (tiny probability).
static void teacher_root_scores_ex(Pos*p,int depth,int*scores,Move*mv,int n,int exact){
 variant=0; memset(TT,0,sizeof(TT)); memset(killers,0,sizeof(killers));
 deadline_ms=now_ms()+1e9; stop_search=0; nodes=0;
 int idx[256]; int heur[256];
 for(int i=0;i<n;i++){idx[i]=i;
   int victim=abs(p->b[mv[i].to]), moving=abs(p->b[mv[i].from]);
   heur[i]=(victim?VAL[victim]*10-VAL[moving]/10:0)+(mv[i].promo?9000:0)
     +pst_of(mv[i].promo?mv[i].promo:moving,mv[i].to,p->side)-pst_of(moving,mv[i].from,p->side);}
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(heur[idx[j]]>heur[idx[i]]){int t=idx[i];idx[i]=idx[j];idx[j]=t;}
 int best=-INF;
 for(int k=0;k<n;k++){int i=idx[k];
   Pos q=*p; make_move(&q,mv[i]);
   int sc;
   Move rm[256]; int nr=gen_legal(&q,rm,0);
   if(nr==0) sc=in_check(&q,q.side)?100000:0;
   else if(k==0||best<=-90000){
     if(depth<=1) sc=-qsearch(&q,-INF,INF,1);
     else sc=-search(&q,depth-1,-INF,INF,1,1);
   } else if(exact){
     if(depth<=1) sc=-qsearch(&q,-INF,INF,1);
     else sc=-search(&q,depth-1,-INF,INF,1,1);
   } else {
     int cap=(best>1200?1200:(best<-1200?-1200:best))-400; // clamp cap so mate scores do not cap every move at mate
     // null-window test: is score > cap? cheap proof for bad moves
     int test;
     if(depth<=1) test=-qsearch(&q,-cap-1,-cap,1);
     else test=-search(&q,depth-1,-cap-1,-cap,1,1);
     if(test>cap){
       if(depth<=1) sc=-qsearch(&q,-INF,-cap,1);
       else sc=-search(&q,depth-1,-INF,-cap,1,1);
       if(sc<cap)sc=cap;
     } else sc=cap; // capped upper bound for soft target
   }
   scores[i]=sc;
   if(sc>best)best=sc;
 }
}
static void teacher_root_scores(Pos*p,int depth,int*scores,Move*mv,int n){teacher_root_scores_ex(p,depth,scores,mv,n,0);}
// student weights file: int8 params [W1(F*H) b1(H) W2(H) b2(1) T(384)] + 4 float32 scales
// or float32 params in same order (ablation). H inferred from file size.
static int load_student(const char*path,int is_float,float**out_params,int*out_H,int feat_mode){
 FILE*f=fopen(path,"rb"); if(!f){fprintf(stderr,"cannot open %s\n",path);return 0;}
 fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
 int F=feat_mode?6:NF_STU;
 int table=feat_mode?0:384;
 long nparam;
 if(is_float){ nparam=sz/4; }
 else { nparam=sz-16; }
 // nparam = F*H + H + H + 1 + table
 long H=(nparam-1-table)/(F+2);
 if(H<=0||F*H+2*H+1+table!=nparam){fprintf(stderr,"bad weights size %ld F=%d table=%d H=%ld\n",sz,F,table,H);fclose(f);return 0;}
 float*params=malloc(sizeof(float)*nparam);
 if(is_float){ if(fread(params,4,nparam,f)!=(size_t)nparam){fclose(f);return 0;} }
 else{
   int8_t*raw=malloc(nparam); float scales[4];
   if(fread(raw,1,nparam,f)!=(size_t)nparam){fclose(f);return 0;}
   if(fread(scales,4,4,f)!=4){fclose(f);return 0;}
   long o1=0,o2=F*H,o3=o2+H,o4=o3+H+1;
   for(long i=0;i<nparam;i++){
     float s=(i<o2)?scales[0]:(i<o3)?scales[1]:(i<o4)?scales[2]:scales[3];
     params[i]=raw[i]*s;
   }
   free(raw);
 }
 fclose(f);
 *out_params=params; *out_H=(int)H;
 return 1;
}
static const int WEAK_IDX[6]={10,11,9,5,14,17};
static float student_score(float*params,int H,int feat_mode,float*xfull,int table_idx){
 int F=feat_mode?6:NF_STU;
 float*W1=params; float*b1=params+F*H; float*W2=b1+H; float b2=W2[H];
 float s=b2;
 for(int h=0;h<H;h++){
   float a=b1[h];
   if(feat_mode){ for(int i=0;i<F;i++)a+=xfull[WEAK_IDX[i]]*W1[i*H+h]; }
   else { for(int i=0;i<F;i++)a+=xfull[i]*W1[i*H+h]; }
   s+=tanhf(a)*W2[h];
 }
 if(!feat_mode) s+=params[F*H+2*H+1+table_idx];
 return s;
}

static void move_str(Move m,char*out){sprintf(out,"%c%d%c%d%s",'a'+m.from%8,m.from/8+1,'a'+m.to%8,m.to/8+1,m.promo?(m.promo==5?"q":m.promo==4?"r":m.promo==3?"b":"n"):"");}
int main(int argc,char**argv){
 init_pst();init_zob();
 if(argc<2){fprintf(stderr,"usage: perft|bestmove|eval|selfplay|features\n");return 1;}
 if(!strcmp(argv[1],"perft")){Pos p;parse_fen(&p,argv[2]);int d=atoi(argv[3]);
   double t=now_ms();uint64_t n=perft(&p,d);printf("%llu %.1fms\n",(unsigned long long)n,now_ms()-t);return 0;}
 if(!strcmp(argv[1],"eval")){Pos p;parse_fen(&p,argv[2]);variant=atoi(argv[3]);printf("%d\n",evaluate(&p));return 0;}
 if(!strcmp(argv[1],"bestmove")){
   // bestmove <fen> <ms> <mode> <seed>   mode: hand|learned|big|greedy|pst|random
   Pos p;parse_fen(&p,argv[2]);int ms=atoi(argv[3]);const char*mode=argv[4];
   if(argc>5)rng_state=strtoull(argv[5],0,10)*2654435761ULL+1;
   Move mv[256];int n=gen_legal(&p,mv,0);
   if(n==0){printf("none\n");return 0;}
   char buf[8];
   if(!strcmp(mode,"random")){move_str(mv[xr()%n],buf);printf("%s 0 0 0\n",buf);return 0;}
   if(!strcmp(mode,"greedy")||!strcmp(mode,"pst")){
     variant=0;int best=-INF;Move bm=mv[0];
     for(int i=0;i<n;i++){Pos q=p;make_move(&q,mv[i]);
       int sc;
       if(!strcmp(mode,"greedy")){int mat=0;for(int j=0;j<64;j++)mat+=(q.b[j]>0?VAL[q.b[j]]:-VAL[-q.b[j]]);sc=p.side*mat;}
       else sc=-eval_hand(&q);
       sc+=(int)(xr()%3);
       if(sc>best){best=sc;bm=mv[i];}}
     move_str(bm,buf);printf("%s %d 1 %d\n",buf,best,n);return 0;}
   variant=!strcmp(mode,"learned")?1:!strcmp(mode,"big")?2:0;
   memset(TT,0,sizeof(TT));
   int score=0,depth=0;double t=now_ms();
   Move bm=root_search(&p,ms,&score,&depth);
   move_str(bm,buf);
   printf("%s %d %d %ld %.1f\n",buf,score,depth,nodes,now_ms()-t);
   return 0;}
 if(!strcmp(argv[1],"selfplay")){
   // selfplay <games> <ms> <seed> <mode> : prints "FEN<TAB>result" sampled positions, result white perspective 1/0.5/0
   int games=atoi(argv[2]),ms=atoi(argv[3]);rng_state=strtoull(argv[4],0,10)*2654435761ULL+1;
   variant=!strcmp(argv[5],"learned")?1:!strcmp(argv[5],"big")?2:0;
   for(int g=0;g<games;g++){
     Pos p;parse_fen(&p,"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -");
     // random opening 6 plies
     for(int i=0;i<6;i++){Move mv[256];int n=gen_legal(&p,mv,0);if(!n)break;make_move(&p,mv[xr()%n]);}
     char fens[300][128];int nf=0;double result=0.5;int ply=0;
     while(ply<300){
       Move mv[256];int n=gen_legal(&p,mv,0);
       if(n==0){result=in_check(&p,p.side)?(p.side>0?0:1):0.5;break;}
       if(p.half>=100){result=0.5;break;}
       if(ply>=8&&ply%4==0&&nf<300)to_fen(&p,fens[nf++]);
       memset(TT,0,sizeof(TT));
       int score,depth;Move bm;
       if(ply<20&&(xr()%100)<15)bm=mv[xr()%n]; // exploration
       else bm=root_search(&p,ms,&score,&depth);
       make_move(&p,bm);ply++;
       // adjudicate hopeless
       if(ply>60){int e=evaluate(&p)*p.side;if(e>900){result=1;break;}if(e<-900){result=0;break;}}
     }
     for(int i=0;i<nf;i++)printf("%s\t%.1f\n",fens[i],result);
     fflush(stdout);
   }
   return 0;}
 if(!strcmp(argv[1],"features_batch")){
   int big=atoi(argv[2]);char line[512];
   while(fgets(line,sizeof(line),stdin)){char*tab=strchr(line,'\t');if(tab)*tab=0;
     Pos p;parse_fen(&p,line);float x[NBF];if(big)features_big(&p,x);else features(&p,x);
     int n=big?NBF:NF;for(int i=0;i<n;i++)printf("%.4f%c",x[i],i==n-1?'\n':' ');}
   return 0;}
 if(!strcmp(argv[1],"features")){
   // features <fen> <big0/1> : prints feature vector
   Pos p;parse_fen(&p,argv[2]);int big=atoi(argv[3]);
   float x[NBF];if(big)features_big(&p,x);else features(&p,x);
   int n=big?NBF:NF;for(int i=0;i<n;i++)printf("%.4f%c",x[i],i==n-1?'\n':' ');
   return 0;}

 if(!strcmp(argv[1],"student")){
   // student <fen> <weights> <int8|float> [weak]
   Pos p;parse_fen(&p,argv[2]);
   int is_float=!strcmp(argv[4],"float");
   int feat_mode=(argc>5&&!strcmp(argv[5],"weak"))?1:0;
   float*params=NULL;int H=0;
   if(!load_student(argv[3],is_float,&params,&H,feat_mode))return 1;
   Move mv[256];int n=gen_legal(&p,mv,0);
   if(n==0){printf("none\n");return 0;}
   Ctx ctx;make_ctx(&p,&ctx);
   int best=0;float bests=-1e30f;
   for(int i=0;i<n;i++){float x[NF_STU];int ti=move_features(&p,mv[i],&ctx,x);
     float s=student_score(params,H,feat_mode,x,ti);
     if(s>bests){bests=s;best=i;}}
   char buf[8];move_str(mv[best],buf);
   printf("%s %.5f %d\n",buf,bests,n);
   free(params);return 0;
 }
 if(!strcmp(argv[1],"teacherdepth")){
   Pos p;parse_fen(&p,argv[2]);int depth=atoi(argv[3]);
   Move mv[256];int n=gen_legal(&p,mv,0);
   if(n==0){printf("none\n");return 0;}
   int scores[256];double t=now_ms();
   teacher_root_scores(&p,depth,scores,mv,n);
   int best=0;for(int i=1;i<n;i++)if(scores[i]>scores[best])best=i;
   char buf[8];move_str(mv[best],buf);
   printf("%s %d %d %.1f\n",buf,scores[best],n,now_ms()-t);
   return 0;
 }
 if(!strcmp(argv[1],"label")){
   // label <depth> <outfile> : stdin FEN lines, binary out per position:
   // uint8 n, then per move uint16 table_idx, int16 clamped score, float32 features[44]
   int depth=atoi(argv[2]);
   FILE*out=fopen(argv[3],"wb"); if(!out){fprintf(stderr,"cannot open out\n");return 1;}
   char line[512]; long npos=0;
   while(fgets(line,sizeof(line),stdin)){
     if(line[0]=='\n'||line[0]==0)continue;
     Pos p;parse_fen(&p,line);
     Move mv[256];int n=gen_legal(&p,mv,0);
     uint8_t nb=(uint8_t)n; fwrite(&nb,1,1,out);
     int scores[256]={0};
     if(n>0)teacher_root_scores(&p,depth,scores,mv,n);
     Ctx ctx; if(n>0)make_ctx(&p,&ctx);
     for(int i=0;i<n;i++){
       float x[NF_STU];int ti=move_features(&p,mv[i],&ctx,x);
       uint16_t t16=(uint16_t)ti;
       int sc=scores[i]; if(sc>30000)sc=30000; if(sc<-30000)sc=-30000;
       int16_t s16=(int16_t)sc;
       fwrite(&t16,2,1,out); fwrite(&s16,2,1,out); fwrite(x,4,NF_STU,out);
     }
     npos++; if(npos%2000==0)fprintf(stderr,"labeled %ld\n",npos);
   }
   fclose(out); fprintf(stderr,"done %ld positions\n",npos);
   return 0;
 }
 if(!strcmp(argv[1],"stufeatures")){
   Pos p;parse_fen(&p,argv[2]);
   Move mv[256];int n=gen_legal(&p,mv,0);
   Ctx ctx;make_ctx(&p,&ctx);
   for(int i=0;i<n;i++){float x[NF_STU];int ti=move_features(&p,mv[i],&ctx,x);
     char buf[8];move_str(mv[i],buf);printf("%s %d",buf,ti);
     for(int j=0;j<NF_STU;j++)printf(" %.4f",x[j]);
     printf("\n");}
   return 0;
 }

 if(!strcmp(argv[1],"rootscores")){
   Pos p;parse_fen(&p,argv[2]);int depth=atoi(argv[3]);int exact=(argc>4&&!strcmp(argv[4],"exact"));
   Move mv[256];int n=gen_legal(&p,mv,0);int scores[256];
   double t=now_ms();teacher_root_scores_ex(&p,depth,scores,mv,n,exact);
   for(int i=0;i<n;i++){char buf[8];move_str(mv[i],buf);printf("%s %d\n",buf,scores[i]);}
   fprintf(stderr,"%.1fms\n",now_ms()-t);
   return 0;
 }
 return 1;
}
