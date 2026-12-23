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
