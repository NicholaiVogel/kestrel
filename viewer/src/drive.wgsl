@group(0) @binding(0) var<storage,read> w:array<f32>;
@group(0) @binding(1) var<storage,read> d:array<f32>;
@group(0) @binding(2) var<storage,read_write> result:array<f32>;
var<workgroup> a:array<f32,128>;
var<workgroup> b:array<f32,96>;
var<workgroup> h:array<f32,96>;
var<workgroup> u:array<f32,20>;
const storm=STORM_ENABLED;
fn obs(j:u32)->f32{
 if(storm && j==97u){return select(0.,1.,abs(d[97])+abs(d[98])+abs(d[99])>.001);}
 if(storm && j==98u){return 0.;}
 return select(d[j],0.,j==99u);
}
fn feature(j:u32)->f32{
 if(j<97u){return d[j];}
 if(j==97u){return 2.*d[j];}
 if(j==98u){return 3.*d[j];}
 if(j==99u){return 5.*d[j];}
 if(j==100u){return 3.*tanh(d[j]);}
 if(j<197u){return h[j-101u];}
 return result[j-197u];
}
fn elu(x:f32)->f32{return select(x, exp(x)-1.,x<0.);}
fn sig(x:f32)->f32{return 1./(1.+exp(-x));}
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) i:u32){
 var v=w[$core_encoder_0_bias+i];
 for(var j=0u;j<100u;j++){v+=w[$core_encoder_0_weight+100u*i+j]*obs(j);}a[i]=elu(v);
 workgroupBarrier();
 if(i<96u){v=w[$core_encoder_2_bias+i];for(var j=0u;j<128u;j++){v+=w[$core_encoder_2_weight+128u*i+j]*a[j];}b[i]=elu(v);}
 workgroupBarrier();
 if(i<96u){var gates:array<f32,3>;for(var g=0u;g<3u;g++){
 let row=i+g*96u;var x=w[$core_cell_bias_ih_l0+row];var y=w[$core_cell_bias_hh_l0+row];
 for(var j=0u;j<96u;j++){x+=w[$core_cell_weight_ih_l0+row*96u+j]*b[j];y+=w[$core_cell_weight_hh_l0+row*96u+j]*d[OBS_LEN+j];}
 if(g<2u){gates[g]=sig(x+y);}else{gates[g]=tanh(x+gates[0]*y);}}
 h[i]=gates[1]*d[OBS_LEN+i]+(1.-gates[1])*gates[2];result[20u+i]=h[i];}
 workgroupBarrier();
 if(i<96u){v=w[$delta_0_bias+i];for(var j=0u;j<96u;j++){v+=w[$delta_0_weight+i*196u+j]*h[j];}for(var j=0u;j<100u;j++){v+=w[$delta_0_weight+i*196u+96u+j]*obs(j);}a[i]=elu(v);}
 workgroupBarrier();
 if(i<64u){v=w[$delta_2_bias+i];for(var j=0u;j<96u;j++){v+=w[$delta_2_weight+i*96u+j]*a[j];}b[i]=elu(v);}
 workgroupBarrier();
 if(i<20u){v=w[$core_out_bias+i];for(var j=0u;j<96u;j++){v+=w[$core_out_weight+i*96u+j]*h[j];}
 var q=w[$delta_4_bias+i];for(var j=0u;j<64u;j++){q+=w[$delta_4_weight+i*64u+j]*b[j];}
 u[i]=v+(1.-obs(97u))*q;}
 workgroupBarrier();
 if(i<20u){
   var y=u[i];
   if(COURSE_ENABLED){
     let off=$head_weight+9u*i;
     let yaw=select(d[99],clamp(d[99],-.12,.12),storm)/YAW_RATE;
     let error=tanh(4.*d[100]);
     var turn=0.;
     for(var k=0u;k<3u;k++){
       var z=1.;
       if(k>0u){
         z=0.;
         for(var j=0u;j<20u;j++){z+=(u[j]-w[$center+j])*w[$basis+20u*(k-1u)+j];}
         z=clamp(z,-2.,2.);
       }
       turn+=z*(w[off+k]+yaw*w[off+k+3u]+error*w[off+k+6u]);
     }
     y+=obs(97u)*turn;
   }else if(d[99]!=0.){
     let off=$turn_weight+6u*i+select(0u,3u,d[99]<0.);
     var turn=w[off];
     for(var k=0u;k<2u;k++){
       var z=0.;
       for(var j=0u;j<20u;j++){z+=(u[j]-w[$center+j])*w[$basis+20u*k+j];}
       turn+=w[off+k+1u]*clamp(z,-2.,2.);
     }
     y+=abs(d[99]/YAW_RATE)*turn;
   }
   result[i]=select(w[$neutral+i]+w[$scale+i]*clamp(y,-1.,1.),y,storm);
 }
 if(storm){
   storageBarrier();
   var x=w[$storm_0_bias+i];
   for(var j=0u;j<217u;j++){x+=w[$storm_0_weight+i*217u+j]*feature(j);}
   a[i]=elu(x);
   workgroupBarrier();
   if(i<64u){var r=w[$storm_2_bias+i];for(var j=0u;j<128u;j++){r+=w[$storm_2_weight+i*128u+j]*a[j];}b[i]=elu(r);}
   workgroupBarrier();
   storageBarrier();
   if(i<20u){var r=w[$storm_4_bias+i];for(var j=0u;j<64u;j++){r+=w[$storm_4_weight+i*64u+j]*b[j];}
     result[i]=w[$neutral+i]+w[$scale+i]*clamp(result[i]+r,-1.,1.);}
 }
}
