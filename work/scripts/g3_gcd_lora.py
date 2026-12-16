"""Official GCD time_lora selection, applied AFTER strict Direct checkpoint load."""
from g3_gcd_common import *
from peft.tuners.lora.layer import Linear
from peft import LoraConfig

def attach_lora(model):
 model.requires_grad_(False)
 unet=model.model.diffusion_model
 replacements=[]
 for parent_name,parent in unet.named_modules():
  for name,child in parent.named_children():
   if ('time' in name or 'time' in parent_name) and isinstance(child,torch.nn.Linear):
    replacements.append((parent,name,child))
 for parent,name,child in replacements:
  setattr(parent,name,Linear(child,'default',LoraConfig(r=16,lora_alpha=1,lora_dropout=0.0),r=16,lora_alpha=1))
 for name,p in model.named_parameters():
  if 'lora_' in name:p.data=p.data.float();p.requires_grad_(True)
 assert all(('lora_' in n)==p.requires_grad for n,p in model.named_parameters())
 return {'rank':16,'alpha':1,'peft_version':'0.22.0','adapted_linear_layers':len(replacements),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'total_parameters':sum(p.numel() for p in model.parameters())}
