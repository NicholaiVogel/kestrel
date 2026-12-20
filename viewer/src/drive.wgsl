@group(0) @binding(0) var<storage,read> w:array<f32>;
@group(0) @binding(1) var<storage,read> d:array<f32>;
@group(0) @binding(2) var<storage,read_write> result:array<f32>;
var<workgroup> a:array<f32,128>;
var<workgroup> b:array<f32,96>;
var<workgroup> h:array<f32,96>;
var<workgroup> u:array<f32,20>;
fn obs(j:u32)->f32{return select(d[j],0.,j==99u);}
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
 u[i]=v+(1.-d[97])*q;}
 workgroupBarrier();
 if(i<20u){
   var y=u[i];
   if(COURSE_ENABLED){
     let off=$head_weight+9u*i;
     let yaw=d[99]/YAW_RATE;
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
     y+=d[97]*turn;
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
   result[i]=w[$neutral+i]+w[$scale+i]*clamp(y,-1.,1.);
 }
}
