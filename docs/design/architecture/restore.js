// The two review paths are separate from the measured M graph. See atlas 15–16, 21–22, 27.
(function(){
  const routes=[
    ['Difix','#71e1d4',[
      ['单张原图','读取已保存的 RGB，做数值归一化。没有第三人称参考图，也不收上一帧记忆。','3 × 720 × 1280',15],
      ['VAE 编码','把图像压到更小的网格，从后验分布采样，乘以 0.18215。同时记下四层中间特征，稍后给解码器使用。','4 × 90 × 160',21],
      ['文字条件','文字支路单独把固定短语 remove degradation 编成 77 个位置。CLIP 的 23 层网络生成条件序列，交叉注意力把文字信息送进图像网络。','77 × 1024',27],
      ['一次去噪','图像、文字和时间步 199 一起进入 U-Net。只预测一次噪声，再由 DDPM 调度器更新潜变量。','ε · 4 × 90 × 160',15],
      ['四层跳接','潜变量除以 0.18215。四组早先保留的激活通过各自的 1 × 1 卷积，按相反顺序加到解码器。','1/8 → 1/4 → 1/2 → 1',21],
      ['还原画面','还原亮度范围，单独存图。楼房的窗格看起来更分明，窗内的分隔仍可能被改动。','RGB · 1280 × 720',15]
    ]],
    ['Fixer','#bd9af6',[
      ['单张原图','把 RGB 映射到 −1 至 1，补上长度为 1 的时间维。这里没有视频历史。','3 × 1 × 720 × 1280',16],
      ['图像分词','先用小波分块和残差编码，再把潜变量标准化。画面的宽和高各缩至八分之一。','16 × 1 × 90 × 160',22],
      ['拼成图块','加入全零掩码，每 2 × 2 格打成一个图块，映射到 1280 维。使用零向量条件，不调用文本编码器。','45 × 80 = 3600',16],
      ['20 层 DiT','每层先让图块互相交换信息，再做条件交叉注意力和前馈变换。时间嵌入调制各层，位置通过旋转编码注入。','20 头 × 64 维 = 1280 维',22],
      ['一步更新','模型在 t = 0.2 做一次预测，再与压缩图像按流匹配公式组合，得到干净潜变量的估计。','x₀ = 0.8z − 0.2 DiT(0.8z, t, c)',16],
      ['还原画面','将特征反标准化，经过分词器的解码端还原画面。这份配置关闭了从编码器到解码器的跳接。','RGB · 1280 × 720',22]
    ]]
  ];
  const panels=[];
  function focus(row,index){
    const [model,color,steps]=routes[row],[name,explain,formula,page]=steps[index];
    const src='restore/valcurve_058_'+model.toLowerCase()+'.png';
    if($('newpic').getAttribute('src')!==src)$('newpic').src=src;
    $('which').textContent=model+'  /  0'+(index+1)+'  /  06';$('which').style.color=color;
    $('rtitle').textContent=name;$('rdesc').textContent=explain;
    $('choice').textContent=model;$('rshape').textContent=formula;
    $('rsrc').href='index.html#p'+page;
    for(const [r,i,b] of panels)b.classList.toggle('active',r===row&&i===index);
  }
  for(const [row,[model,color,steps]] of routes.entries()){
    const group=node('div','branch');group.style.setProperty('--tint',color);
    group.append(node('b','',model));
    steps.forEach(([name],i)=>{
      const btn=node('button','',name);panels.push([row,i,btn]);
      btn.onfocus=btn.onpointerenter=btn.onclick=()=>focus(row,i);group.append(btn);
    });
    $('branches').append(group);
  }
  $('divider').oninput=e=>$('window').style.setProperty('--x',e.target.value+'%');
  $('other').onclick=()=>{focus(0,1);$('repair').showModal()};
})();
