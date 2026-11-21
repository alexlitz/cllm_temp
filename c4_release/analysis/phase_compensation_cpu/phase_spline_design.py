import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,torch,time,json
from pathlib import Path
torch.set_num_threads(2)
HORIZON=20000
theta=np.array([1e6**(-j/32) for j in range(24,32)])
positions=np.arange(HORIZON+1,dtype=np.float64)
x=1/(positions+1)
y=np.stack((np.cos(positions[:,None]*theta),np.sin(positions[:,None]*theta)),axis=-1).reshape(-1,16)
def design(stride=32,sharp=32,adaptive=.125):
 positions=[0]
 while positions[-1]<HORIZON:
  step=max(1,min(stride,int(np.sqrt(adaptive*(positions[-1]+1)))))
  positions.append(min(HORIZON,positions[-1]+step))
 p=np.array(positions,dtype=float)[::-1]
 k=1/(p+1)
 target=np.stack((np.cos(p[:,None]*theta),np.sin(p[:,None]*theta)),axis=-1).reshape(-1,16)
 m=np.diff(target,axis=0)/np.diff(k)[:,None]
 coef=m[1:]-m[:-1]
 alpha=sharp/np.minimum(np.diff(k)[:-1],np.diff(k)[1:])
 return k[1:-1],alpha,coef,target[-1]-k[-1]*m[-1],m[-1]
def evaluate(stride,sharp):
 knots,alpha,coef,b,c=design(stride,sharp)
 k=torch.tensor(knots,dtype=torch.float32);a=torch.tensor(alpha,dtype=torch.float32);co=torch.tensor(coef/alpha[:,None],dtype=torch.float32)
 out=[]
 for start in range(0,len(x),256):
  xx=torch.tensor(x[start:start+256],dtype=torch.float32)
  q=torch.nn.functional.silu(k*a-xx[:,None]*a)
  out.append((q@co+xx[:,None]*torch.tensor(c,dtype=torch.float32)+torch.tensor(b,dtype=torch.float32)).numpy())
 pred=np.concatenate(out);z=pred.reshape(-1,8,2)
 truth=y.reshape(-1,8,2)
 rad=(z*z).sum(-1)-1
 angle=np.angle((z[:,:,0]+1j*z[:,:,1])/(truth[:,:,0]+1j*truth[:,:,1]))
 metrics=dict(stride=stride,sharpness=sharp,knots=len(k),units=len(k)+2,max_abs_component_error=float(abs(pred-y).max()),
              max_abs_radius_squared_error=float(abs(rad).max()),max_abs_angle_error=float(abs(angle).max()),
              worst_position=int(np.unravel_index(abs(pred-y).argmax(),pred.shape)[0]),
              zero_position=pred[0].tolist())
 return pred,metrics
if __name__=='__main__':
 rows=[]
 for stride in (64,32,16):
  for sharp in (16,64):
   pred,m=evaluate(stride,sharp);rows.append(m);print(m,flush=True)
   np.save(f'/tmp/phase_spline_s{stride}_g{sharp}.npy',pred)
 Path('/tmp/phase_spline_design.json').write_text(json.dumps(rows,indent=2)+'\n')
