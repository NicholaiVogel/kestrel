// One workgroup, one policy decision. All attention, normalization, recurrence and output layers stay on device.
@group(0) @binding(0) var<storage,read> w:array<f32>;
@group(0) @binding(1) var<storage,read> inputData:array<f32>;
@group(0) @binding(2) var<storage,read_write> result:array<f32>;
const command=IS_COMMAND;
var<workgroup> x:array<f32,295>;
var<workgroup> tok:array<f32,224>;
var<workgroup> z:array<f32,224>;
var<workgroup> qkv:array<f32,672>;
var<workgroup> ff:array<f32,448>;
var<workgroup> gates:array<f32,384>;
var<workgroup> mem:array<f32,64>;
var<workgroup> hidden:array<f32,128>;
fn gelu(v:f32)->f32{
 let t=1.0/(1.0+0.3275911*abs(v)*0.7071067812);
 let erf=1.0-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*exp(-0.5*v*v);
 return 0.5*v*(1.0+sign(v)*erf);
}
fn sig(v:f32)->f32{return 1.0/(1.0+exp(-v));}
fn normalizeRow(i:u32,a:u32,b:u32){
 let start=(i/32u)*32u; var avg=0.0;var v=0.0;
 for(var k=0u;k<32u;k++){avg+=tok[start+k];}avg*=0.03125;
 for(var k=0u;k<32u;k++){let d=tok[start+k]-avg;v+=d*d;}
 z[i]=(tok[i]-avg)*inverseSqrt(v*0.03125+0.00001)*w[a+i%32u]+w[b+i%32u];
}
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) id:u32){
 for(var i=id;i<INPUT_SIZE;i+=128u){if(command){x[i]=inputData[i];}else{x[i]=clamp((inputData[i]-w[$mean+i])/w[$std+i],-10.0,10.0);}}
 workgroupBarrier();
 for(var i=id;i<224u;i+=128u){
  let t=i/32u;let j=i%32u;var size=38u;var a=$pose_weight;var b=$pose_bias;var ptr=t*38u;
  if(t==4u){size=45u;a=$intent_weight;b=$intent_bias;ptr=152u;}
  if(t==5u){size=80u;a=$joints_weight;b=$joints_bias;ptr=184u;}
  if(t==6u){size=18u;a=$body_weight;b=$body_bias;ptr=264u;}
  if(command){size=20u;ptr=t*20u;if(t==4u){size=3u;ptr=97u;}if(t==5u){size=80u;ptr=0u;}if(t==6u){size=17u;ptr=80u;}}
  var v=w[b+j];for(var k=0u;k<size;k++){let at=select(ptr+k,250u+k,t==4u && k>=32u);v+=w[a+j*size+k]*x[at];}tok[i]=v+w[$tags+i];
 }
 workgroupBarrier();
 for(var layer=0u;layer<3u;layer++){
  for(var i=id;i<224u;i+=128u){normalizeRow(i,$block_pre_weight,$block_pre_bias);}workgroupBarrier();
  for(var i=id;i<672u;i+=128u){let j=i%96u;var v=w[$block_qkv_bias+j];for(var k=0u;k<32u;k++){v+=z[i/96u*32u+k]*w[$block_qkv_weight+j*32u+k];}qkv[i]=v;}
  workgroupBarrier();
  for(var i=id;i<224u;i+=128u){
   let head=(i%32u)/8u*8u;let query=i/32u*96u+head;
   var scores:array<f32,7>;var top=-1e30;
   for(var j=0u;j<7u;j++){var dotp=0.0;for(var k=0u;k<8u;k++){dotp+=qkv[query+k]*qkv[j*96u+32u+head+k];}scores[j]=dotp*0.35355339059;top=max(top,scores[j]);}
   var value=0.0;var total=0.0;for(var j=0u;j<7u;j++){let alpha=exp(scores[j]-top);total+=alpha;value+=qkv[j*96u+64u+i%32u]*alpha;}z[i]=value/total;
  }
  workgroupBarrier();
  for(var i=id;i<224u;i+=128u){let j=i%32u;var v=w[$block_mix_bias+j];for(var k=0u;k<32u;k++){v+=w[$block_mix_weight+j*32u+k]*z[i/32u*32u+k];}tok[i]+=v;}
  workgroupBarrier();
  for(var i=id;i<224u;i+=128u){normalizeRow(i,$block_ff_0_weight,$block_ff_0_bias);}workgroupBarrier();
  for(var i=id;i<448u;i+=128u){let j=i%64u;var v=w[$block_ff_1_bias+j];for(var k=0u;k<32u;k++){v+=w[$block_ff_1_weight+j*32u+k]*z[i/64u*32u+k];}ff[i]=gelu(v);}workgroupBarrier();
  for(var i=id;i<224u;i+=128u){let j=i%32u;var v=w[$block_ff_3_bias+j];for(var k=0u;k<64u;k++){v+=w[$block_ff_3_weight+j*64u+k]*ff[i/32u*64u+k];}tok[i]+=v;}
  workgroupBarrier();
 }
 for(var i=id;i<224u;i+=128u){normalizeRow(i,$norm_weight,$norm_bias);}workgroupBarrier();
 for(var i=id;i<192u;i+=128u){var v=w[$gru_bias_ih+i];var h=w[$gru_bias_hh+i];
  for(var k=0u;k<224u;k++){v+=z[k]*w[$gru_weight_ih+i*224u+k];}
  for(var k=0u;k<64u;k++){h+=inputData[INPUT_SIZE+k]*w[$gru_weight_hh+i*64u+k];}
  gates[i]=v;gates[192u+i]=h;
 }
 workgroupBarrier();
 if(id<64u){let r=sig(gates[id]+gates[192u+id]);let u=sig(gates[64u+id]+gates[256u+id]);let n=tanh(gates[128u+id]+r*gates[320u+id]);mem[id]=n+u*(inputData[INPUT_SIZE+id]-n);result[20u+id]=mem[id];}
 workgroupBarrier();
 var v=w[$readout_0_bias+id];for(var k=0u;k<64u;k++){v+=mem[k]*w[$readout_0_weight+id*64u+k];}hidden[id]=v*sig(v);
 workgroupBarrier();
 if(id<20u){var a=w[$out_bias+id];for(var k=0u;k<128u;k++){a+=hidden[k]*w[$out_weight+id*128u+k];}result[id]=clamp(a*w[$scale+id]+w[$offset+id],w[$low+id],w[$high+id]);}
}