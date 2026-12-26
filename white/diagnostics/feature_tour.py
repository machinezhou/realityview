"""Export small, local, measured tensor views for the architecture explorer."""
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch import nn

from collect24 import digest
from temporal import Temporal, Surround
from generator import Generator

ATLAS = Path("docs/design/architecture")
CAMERAS = ["前", "后", "左", "右"]


class Gallery:
    """Observe only the first frame of the final window, including functional ops."""

    def __init__(self, out):
        self.dir = out / "tensors"
        self.dir.mkdir()
        self.rows = {}
        self.taps = {}
        self.seen = set()
        self.sheets = []
        self.callbacks = []
        self.methods = {fn.__code__: fn.__name__ for fn in
                        (Surround.aggregate, Generator.observe, Generator.context,
                         Temporal.forward, Generator.refine)}

    def raw(self, key, array):
        image = Image.fromarray(array)
        image.save(self.dir / (key + ".webp"), lossless=True, method=4)

    def plane(self, key, array, label, mode="signed"):
        if isinstance(array, torch.Tensor):
            array = array.detach().float().cpu().numpy()
        if mode == "signed":
            v = max(float(np.quantile(np.abs(array), .995)), 1e-8)
            array = .5 + .5 * array / v
        elif mode == "labels":
            array = np.where(array > 0, .14 + np.mod(array * .618, .86), 0.)
        elif mode == "depth":
            array = np.where(array > 0, np.exp(-array / 20), 0.)
        pic = np.uint8(255 * np.clip(array, 0, 1))
        self.rows[key] = dict(index=len(self.sheets), label=label, mode=mode,
                              aspect=round(array.shape[1]/array.shape[0], 5))
        assert self.rows[key]["index"] == len(self.rows)-1, key
        # One byte per sample. Reserve the upper half of the palette for unsigned data.
        thumb = np.asarray(Image.fromarray(pic).resize((256, 144), Image.Resampling.BILINEAR))
        self.sheets.append(thumb // 2 + (0 if mode == "signed" else 128))

    def leaf(self, name):
        def hook(module, inputs, output):
            if name in self.seen:
                return
            self.seen.add(name)
            enc = name.startswith("surround.encoder.") or name == "reduce"
            match = name.startswith("surround.match.")
            value = output[3 if enc or match else 0, 0]
            if match:
                value = value[:90]
            view = "右鱼眼" if enc else "右路第 1 槽" if match else "目标视角"
            if isinstance(module, nn.Conv2d):
                op = ("逐通道卷积" if module.groups > 1 else "卷积") + " %d×%d" % module.kernel_size
                if module.stride[0] != 1:
                    op += "  步幅 " + str(module.stride[0])
            elif isinstance(module, nn.GroupNorm):
                op = "分组归一化 · %d 组" % module.num_groups
            elif isinstance(module, nn.PixelShuffle):
                op = "通道展开 ×%d" % module.upscale_factor
            elif isinstance(module, nn.PixelUnshuffle):
                op = "像素收拢 ×%d" % module.downscale_factor
            else:
                op = type(module).__name__
            self.plane(name, value, view+" · 通道 0")
            self.taps[name] = [op, list(inputs[0].shape), list(output.shape)]
            if name == "stem.0":
                self.plane("planes", inputs[0][0, 6], "24 层中的实例边缘", "unit")
            if name == "gates":
                self.plane("warp", inputs[0][0, 144], "对齐的历史 · 通道 0")
                self.plane("keep", output[0, 144].sigmoid(), "保留门 · 通道 0", "unit")
                self.plane("reset", output[0, 0].sigmoid(), "重置门 · 通道 0", "unit")
            if name == "update":
                self.plane("proposal", output[0, 0].tanh(), "候选记忆 · 通道 0")
            if name == "gate":
                self.plane("detailGate", output[0, 0].sigmoid(), "细节门值 · 0 至 1", "unit")
            if name == "inject":
                self.plane("injected", inputs[0][0, 0], "过门后 · 通道 0")
            if name == "rgb.out.0":
                self.plane("bodyAdd", inputs[0][0, 0], "局部残差相加 · 通道 0")
        return hook

    def returned(self, frame, event, ret):
        if event != "return" or frame.f_code not in self.methods or ret is None:
            return
        fields = frame.f_locals
        tag = self.methods[frame.f_code]
        if tag == "aggregate":
            self.plane("z8", fields["z"][0, 0], "粗格轴深 · 近处亮", "depth")
            self.plane("uv", fields["uv"][0, 3, 0, :, :, 0], "右路第 1 槽 · 水平坐标")
            self.plane("gridRight", fields["grid"][0, 3, 0, :, :, 0], "修正后右路第 1 槽 · 水平坐标")
            self.plane("sample", fields["features"][3, 0, :90], "右路第 1 槽 · 通道 0")
            self.plane("ok", fields["valid"][0, 3, 0], "右路第 1 槽 · 有效域", "unit")
            self.plane("score", torch.where(fields["valid"][0, 3, 0], fields["logits"][0, 12], 0.),
                       "右路第 1 槽 · 加偏置，遮罩区显示为零")
            self.plane("weights", ret[1][0, 12], "右路第 1 槽 · 权重", "unit")
            self.plane("null", 1-ret[1][0].sum(0), "空槽权重", "unit")
            self.plane("total", ret[1][0].sum(0), "非空权重和", "unit")
            self.plane("appearance", ret[0][0, 0], "加权外观 · 通道 0")
            self.plane("scene", fields["scene"][0, :, 0, 0].view(6, 8), "48 个均值 · 排成 6 行")
        elif tag == "context":
            self.plane("bins", fields["bins"][0, 0].view(8, 32), "方向箱 · 通道 0")
        elif tag == "observe":
            self.plane("z4", fields["d"][0, 0], "细格轴深 · 近处亮", "depth")
            self.plane("pick", fields["pick"][0, 3, 0] / 3, "右路所选槽 · 由暗到亮 1 至 4", "unit")
            self.plane("fineGrid", fields["grid"][0, 3, :, :, 0], "右路细格 · 水平坐标")
            self.plane("fineOK", fields["valid"][0, 3], "右路细格 · 有效域", "unit")
            self.plane("mass", fields["mass"][0, 3], "右路细格 · 实际权重", "unit")
            self.plane("detail", ret[1][0, 0], "合并细节 · 通道 0")
            self.plane("environmentSum", ret[0][0, 48], "场景加方向 · 通道 0")
        elif tag == "forward":
            self.plane("state", fields["skip"][0, 144], "更新后记忆 · 通道 0")
            self.plane("grid", ret[3][0, :, :, 0], "回采网格 · 水平坐标")
            self.plane("historyOK", ret[4][0], "历史有效域", "unit")
        elif tag == "refine":
            self.plane("refined", ret[0, 0], "近场加细节 · 通道 0")

    def start(self, net, batch, history):
        _, z, normal, sem, ids, flow, attrib, _ = batch
        self.plane("depth", z[0], "第三人称轴深 · 近处亮", "depth")
        self.plane("normal", normal[0, 2], "表面法线 · z 分量")
        self.plane("class", sem[0], "语义编号 · 伪彩", "labels")
        self.plane("instance", ids[0], "物体编号 · 伪彩", "labels")
        self.plane("flow", flow[0, 0], "向上一帧回找 · 水平位移")
        self.plane("attributes", attrib[0, 2]/255, "属性 · 覆盖率", "unit")
        self.plane("previous", history[0, 0], "第 55 帧记忆 · 通道 0")
        for name, mod in net.named_modules():
            if not list(mod.children()):
                self.callbacks.append(mod.register_forward_hook(self.leaf(name)))
            elif name in ("middle.1", "deep.1", "deep.2", "up4.1"):
                def residual(m, args, out, key=name):
                    self.plane(key, out[0, 0], "残差相加 · 通道 0")
                self.callbacks.append(mod.register_forward_hook(residual))
        assert sys.getprofile() is None
        sys.setprofile(self.returned)

    def finish(self, clip, stored, out):
        sys.setprofile(None)
        for handle in self.callbacks:
            handle.remove()
        expected = json.loads((ATLAS/"trace.json").read_text())
        for call in expected["window"]:
            assert self.taps[call["name"]][1:] == [call["input"], call["output"]]
        assert len(self.taps) == len(expected["single"])
        fish = np.load(Path(clip["src"])/"056_fish.npy", allow_pickle=False)
        for i, name in enumerate(CAMERAS):
            self.raw("fish"+str(i), fish[i])
        for i, key in enumerate(("reference", "parent", "result")):
            self.raw(key, stored[0, :, i*1280:(i+1)*1280])
        while len(self.sheets) % 8:
            self.sheets.append(np.zeros((144, 256), np.uint8))
        texture = np.vstack([np.hstack(self.sheets[i:i+8]) for i in range(0, len(self.sheets), 8)])
        image = Image.fromarray(texture)
        palette = []
        for ramp in [[[208,154,251],[109,84,194],[18,27,55],[13,153,188],[162,255,218]],
                     [[7,15,36],[43,60,127],[27,148,180],[100,230,198],[255,224,123]]]:
            palette.extend(np.uint8(np.stack([np.interp(np.linspace(0, 4, 128), range(5), c)
                                               for c in zip(*ramp)], 1)).flatten().tolist())
        image.putpalette(palette)
        image.save(self.dir/"values.png", optimize=True)
        graph = {}
        for node in ET.parse(ATLAS/"Network.svg").getroot().findall(".//{*}g[@data-key]"):
            text = [t.text for t in node.findall(".//{*}text")]
            graph[node.get("data-key")] = [node.get("data-from").split(), node.get("data-page"), text[:4]]
        trace = json.loads((out/"trace.json").read_text())
        assert trace["checkpoint"] == expected["checkpoint"]
        scene = Path(clip["dst"])/"input"/"056.json"
        record = json.loads(scene.read_text())
        assert [record["frame"], record["ns"]] == trace["time"]
        actors = [[a["bottom"][:2], a["size"][:2], [row[:2] for row in a["rotation"][:2]]]
                  for a in record["actors"]]
        data = dict(actors=actors, scene=digest(scene), trace=trace, graph=graph, layers=self.taps, maps=self.rows,
                    exporter=digest(Path(__file__)), files={f.name:digest(f) for f in sorted(self.dir.iterdir())})
        (self.dir/"sample.js").write_text("globalThis.RV_SAMPLE="+json.dumps(
            data, ensure_ascii=False, separators=(",", ":"))+";\n")
