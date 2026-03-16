import os.path
import logging
import torch
import argparse
import json
import glob
import cv2
import numpy as np
import torch.nn.functional as F

from pprint import pprint
from utils.model_summary import get_model_activation, get_model_flops
from utils import utils_logger
from utils import utils_image as util



import cv2
import numpy as np
import torch.nn.functional as F

def tensor_to_cv2(tensor):
    img = tensor.detach().cpu().numpy()[0]
    img = np.transpose(img, (1, 2, 0))
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def canny_process(out_hat, out_rsm, out_mb):
    img_hat = tensor_to_cv2(out_hat)
    img_rsm = tensor_to_cv2(out_rsm)
    
    edge_hat = cv2.Canny(img_hat, 50, 150)
    edge_rsm = cv2.Canny(img_rsm, 50, 150)
    
    edge_hat_t = torch.from_numpy(edge_hat).to(out_hat.device).unsqueeze(0).unsqueeze(0) / 255.0
    edge_rsm_t = torch.from_numpy(edge_rsm).to(out_hat.device).unsqueeze(0).unsqueeze(0) / 255.0
    
    mask_or = torch.clamp(edge_hat_t + edge_rsm_t, 0.0, 1.0)
    mask_and = edge_hat_t * edge_rsm_t
    mask_xor = mask_or - mask_and
    mask_other = 1.0 - mask_or
    
    res = mask_xor * out_hat + \
          mask_and * (out_hat + out_rsm) * 0.5 + \
          mask_other * (0.4995 * out_rsm + 0.4995 * out_hat + 0.001 * out_mb)
    return res

def tta_forward(x, forward_fn):
    y0 = forward_fn(x)
    y1 = torch.flip(forward_fn(torch.flip(x, [2])), [2])
    y2 = torch.flip(forward_fn(torch.flip(x, [3])), [3])
    y3 = torch.flip(forward_fn(torch.flip(x, [2, 3])), [2, 3])
    y4 = torch.transpose(forward_fn(torch.transpose(x, 2, 3)), 2, 3)
    y5 = torch.transpose(torch.flip(forward_fn(torch.flip(torch.transpose(x, 2, 3), [2])), [2]), 2, 3)
    y6 = torch.transpose(torch.flip(forward_fn(torch.flip(torch.transpose(x, 2, 3), [3])), [3]), 2, 3)
    y7 = torch.transpose(torch.flip(forward_fn(torch.flip(torch.transpose(x, 2, 3), [2, 3])), [2, 3]), 2, 3)
    return (y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7) / 8.0

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

def tensor_to_cv2(tensor):
    img = tensor.detach().cpu().numpy()[0]
    img = np.transpose(img, (1, 2, 0))
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def canny_process(out_hat, out_rsm, out_mb):
    img_hat = tensor_to_cv2(out_hat)
    img_rsm = tensor_to_cv2(out_rsm)
    
    edge_hat = cv2.Canny(img_hat, 50, 150)
    edge_rsm = cv2.Canny(img_rsm, 50, 150)
    
    edge_hat_t = torch.from_numpy(edge_hat).to(out_hat.device).unsqueeze(0).unsqueeze(0) / 255.0
    edge_rsm_t = torch.from_numpy(edge_rsm).to(out_hat.device).unsqueeze(0).unsqueeze(0) / 255.0
    
    mask_or = torch.clamp(edge_hat_t + edge_rsm_t, 0.0, 1.0)
    mask_and = edge_hat_t * edge_rsm_t
    mask_xor = mask_or - mask_and
    mask_other = 1.0 - mask_or
    
    res = mask_xor * out_hat + \
          mask_and * (out_hat + out_rsm) * 0.5 + \
          mask_other * (0.4995 * out_rsm + 0.4995 * out_hat + 0.001 * out_mb)
    return res

def tta_forward(x, forward_fn):
    y0 = forward_fn(x)
    y1 = torch.flip(forward_fn(torch.flip(x, [2])), [2])
    y2 = torch.flip(forward_fn(torch.flip(x, [3])), [3])
    y3 = torch.flip(forward_fn(torch.flip(x, [2, 3])), [2, 3])
    y4 = torch.transpose(forward_fn(torch.transpose(x, 2, 3)), 2, 3)
    y5 = torch.transpose(torch.flip(forward_fn(torch.flip(torch.transpose(x, 2, 3), [2])), [2]), 2, 3)
    y6 = torch.transpose(torch.flip(forward_fn(torch.flip(torch.transpose(x, 2, 3), [3])), [3]), 2, 3)
    y7 = torch.transpose(torch.flip(forward_fn(torch.flip(torch.transpose(x, 2, 3), [2, 3])), [2, 3]), 2, 3)
    return (y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7) / 8.0

class EnsembleModel(nn.Module):
    def __init__(self, hat, rsm, mb, tile=512, tile_overlap=128, scale=1):
        super().__init__()
        self.hat = hat
        self.rsm = rsm
        self.mb = mb
        self.tile = tile
        self.tile_overlap = tile_overlap
        self.scale = scale

    def forward_hat(self, img_lq):
        b, c, h, w = img_lq.size()
        tile = min(self.tile, h, w)
        stride = tile - self.tile_overlap
        h_idx_list = list(range(0, h - tile, stride)) + [h - tile] if h > tile else [0]
        w_idx_list = list(range(0, w - tile, stride)) + [w - tile] if w > tile else [0]
        E0 = torch.zeros(b, c, h * self.scale, w * self.scale).type_as(img_lq)
        W0 = torch.zeros_like(E0)

        for h_idx in h_idx_list:
            for w_idx in w_idx_list:
                in_patch = img_lq[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
                out_patch0 = self.hat(in_patch)
                out_patch_mask0 = torch.ones_like(out_patch0)
                E0[..., h_idx * self.scale:(h_idx + tile) * self.scale, w_idx * self.scale:(w_idx + tile) * self.scale].add_(out_patch0)
                W0[..., h_idx * self.scale:(h_idx + tile) * self.scale, w_idx * self.scale:(w_idx + tile) * self.scale].add_(out_patch_mask0)
        return E0.div_(W0)

    def forward_rsm(self, img_lq):
        h, w = img_lq.shape[2:]
        if max(h, w) > 3000:
            if w > h:
                left = img_lq[:, :, :, :w // 2]
                right = img_lq[:, :, :, w // 2:]
            else:
                left = img_lq[:, :, :h // 2, :]
                right = img_lq[:, :, h // 2:, :]

            def process_image_part(image_part, factor=8):
                input_ = image_part
                h_part, w_part = input_.shape[2], input_.shape[3]
                H_part, W_part = ((h_part + factor - 1) // factor) * factor, ((w_part + factor - 1) // factor) * factor
                padh = H_part - h_part
                padw = W_part - w_part
                if padh > 0 or padw > 0:
                    input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')
                particial = self.rsm(input_)
                return particial[:, :, :h_part, :w_part]

            restored_left = process_image_part(left)
            restored_right = process_image_part(right)

            if w > h:
                return torch.cat([restored_left, restored_right], dim=3)
            else:
                return torch.cat([restored_left, restored_right], dim=2)
        else:
            factor = 8
            h_part, w_part = img_lq.shape[2], img_lq.shape[3]
            H_part, W_part = ((h_part + factor - 1) // factor) * factor, ((w_part + factor - 1) // factor) * factor
            padh = H_part - h_part
            padw = W_part - w_part
            if padh > 0 or padw > 0:
                input_ = F.pad(img_lq, (0, padw, 0, padh), 'reflect')
                output = self.rsm(input_)
                return output[:, :, :h_part, :w_part]
            return self.rsm(img_lq)

    def forward_mb(self, img_lq):
        factor = 8
        h_part, w_part = img_lq.shape[2], img_lq.shape[3]
        H_part, W_part = ((h_part + factor - 1) // factor) * factor, ((w_part + factor - 1) // factor) * factor
        padh = H_part - h_part
        padw = W_part - w_part
        if padh > 0 or padw > 0:
            input_ = F.pad(img_lq, (0, padw, 0, padh), 'reflect')
            output = self.mb(input_)
            return output[:, :, :h_part, :w_part]
        return self.mb(img_lq)

    def forward(self, img_lq):
        # TTA for HAT and Restormer
        out_hat = tta_forward(img_lq, self.forward_hat)
        out_rsm = tta_forward(img_lq, self.forward_rsm)
        
        # MambaIR without TTA
        out_mb = self.forward_mb(img_lq)
        
        output = canny_process(out_hat, out_rsm, out_mb)
        return output

def select_model(args, device):
    model_id = args.model_id
    if model_id == 4:
        name, data_range = f"{model_id:02}_DDU_baseline", 1.0
        from models.team04_HDU import HAT_v1, RestormerLocal, MambaIR
        
        hat_model_path = os.path.join('model_zoo', 'team04_HDU_02.pth')
        rsm_model_path = os.path.join('model_zoo', 'team04_HDU_01.pth')
        mb_model_path = os.path.join('model_zoo', 'team04_HDU_03.pth')
        
        hat = HAT_v1()
        rsm = RestormerLocal()
        mb = MambaIR(upscale=1, in_chans=3, img_size=256, img_range=1., d_state=16, depths=[6, 6, 6, 6, 6, 6], embed_dim=180, mlp_ratio=1.2)
        
        hat.load_state_dict(torch.load(hat_model_path)['params_ema'])
        rsm.load_state_dict(torch.load(rsm_model_path)['params'], strict=True)
        mb_ckpt = torch.load(mb_model_path)
        mb.load_state_dict(mb_ckpt.get('params_ema', mb_ckpt.get('params', mb_ckpt)), strict=True)
    else:
        raise NotImplementedError(f"Model {model_id} is not implemented.")

    model = EnsembleModel(hat, rsm, mb, tile=512)
    model.eval()
    for k, v in model.named_parameters():
        v.requires_grad = False
    model = model.to(device)
    
    tile = 512
    return model, name, data_range, tile


def select_dataset(data_dir, mode):
    if mode == "test":
        path = [
            (
                os.path.join(data_dir, f"DIV2K_test_noise50/{i:04}.png"),
                os.path.join(data_dir, f"DIV2K_test_HR/{i:04}.png")
            ) for i in range(901, 910)
        ]
        # [f"DIV2K_test_LR/{i:04}.png" for i in range(901, 1001)]
    elif mode == "valid":
        path = [
            (
                os.path.join(data_dir, f"DIV2K_valid_noise50/{i:04}.png"),
                os.path.join(data_dir, f"DIV2K_valid_HR/{i:04}.png")
            ) for i in range(801, 810)
        ]
    elif mode == "hybrid_test":
        path = [
            (
                p.replace("_HR", "_LR").replace(".png", "noise50.png"),
                p
            ) for p in sorted(glob.glob(os.path.join(data_dir, "LSDIR_DIV2K_test_HR/*.png")))
        ]
    else:
        raise NotImplementedError(f"{mode} is not implemented in select_dataset")
    return path


def forward(img_lq, model, tile=None, tile_overlap=128, scale=1):
    return model(img_lq)


def run(model, model_name, data_range, tile, logger, device, args, mode="test"):
    sf = 4
    border = sf
    results = dict()
    results[f"{mode}_runtime"] = []
    results[f"{mode}_psnr"] = []
    if args.ssim:
        results[f"{mode}_ssim"] = []
    # results[f"{mode}_psnr_y"] = []
    # results[f"{mode}_ssim_y"] = []

    # --------------------------------
    # dataset path
    # --------------------------------
    data_path = select_dataset(args.data_dir, mode)
    save_path = os.path.join(args.save_dir, model_name, mode)
    util.mkdir(save_path)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for i, (img_noisy, img_hr) in enumerate(data_path):
        # print(img_noisy)
        # print(img_hr)
        # --------------------------------
        # (1) img_noisy
        # --------------------------------
        img_name, ext = os.path.splitext(os.path.basename(img_hr))
        img_noisy = util.imread_uint(img_noisy, n_channels=3)
        # print(img_noisy.shape)
        img_noisy = util.uint2tensor4(img_noisy, data_range)
        img_noisy = img_noisy.to(device)

        # --------------------------------
        # (2) img_dn
        # --------------------------------
        start.record()
        img_dn = forward(img_noisy, model, tile)
        end.record()
        torch.cuda.synchronize()
        results[f"{mode}_runtime"].append(start.elapsed_time(end))  # milliseconds
        img_dn = util.tensor2uint(img_dn, data_range)

        # --------------------------------
        # (3) img_hr
        # --------------------------------
        img_hr = util.imread_uint(img_hr, n_channels=3)
        img_hr = img_hr.squeeze()
        img_hr = util.modcrop(img_hr, sf)

        # --------------------------------
        # PSNR and SSIM
        # --------------------------------

        # print(img_dn.shape, img_hr.shape)
        psnr = util.calculate_psnr(img_dn, img_hr, border=border)
        results[f"{mode}_psnr"].append(psnr)

        if args.ssim:
            ssim = util.calculate_ssim(img_dn, img_hr, border=border)
            results[f"{mode}_ssim"].append(ssim)
            logger.info("{:s} - PSNR: {:.2f} dB; SSIM: {:.4f}.".format(img_name + ext, psnr, ssim))
        else:
            logger.info("{:s} - PSNR: {:.2f} dB".format(img_name + ext, psnr))

        # if np.ndim(img_hr) == 3:  # RGB image
        #     img_dn_y = util.rgb2ycbcr(img_dn, only_y=True)
        #     img_hr_y = util.rgb2ycbcr(img_hr, only_y=True)
        #     psnr_y = util.calculate_psnr(img_dn_y, img_hr_y, border=border)
        #     ssim_y = util.calculate_ssim(img_dn_y, img_hr_y, border=border)
        #     results[f"{mode}_psnr_y"].append(psnr_y)
        #     results[f"{mode}_ssim_y"].append(ssim_y)
        # print(os.path.join(save_path, img_name+ext))
        util.imsave(img_dn, os.path.join(save_path, img_name + ext))

    results[f"{mode}_memory"] = torch.cuda.max_memory_allocated(torch.cuda.current_device()) / 1024 ** 2
    results[f"{mode}_ave_runtime"] = sum(results[f"{mode}_runtime"]) / len(results[f"{mode}_runtime"])  # / 1000.0
    results[f"{mode}_ave_psnr"] = sum(results[f"{mode}_psnr"]) / len(results[f"{mode}_psnr"])
    if args.ssim:
        results[f"{mode}_ave_ssim"] = sum(results[f"{mode}_ssim"]) / len(results[f"{mode}_ssim"])
    # results[f"{mode}_ave_psnr_y"] = sum(results[f"{mode}_psnr_y"]) / len(results[f"{mode}_psnr_y"])
    # results[f"{mode}_ave_ssim_y"] = sum(results[f"{mode}_ssim_y"]) / len(results[f"{mode}_ssim_y"])
    logger.info("{:>16s} : {:<.3f} [M]".format("Max Memery", results[f"{mode}_memory"]))  # Memery
    logger.info("------> Average runtime of ({}) is : {:.6f} seconds".format("test" if mode == "test" else "valid",
                                                                             results[f"{mode}_ave_runtime"]))

    return results


def main(args):
    utils_logger.logger_info("NTIRE2025-Dn50", log_path="NTIRE2025-Dn50.log")
    logger = logging.getLogger("NTIRE2025-Dn50")

    # --------------------------------
    # basic settings
    # --------------------------------
    torch.cuda.current_device()
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    json_dir = os.path.join(os.getcwd(), "results.json")
    if not os.path.exists(json_dir):
        results = dict()
    else:
        with open(json_dir, "r") as f:
            results = json.load(f)

    # --------------------------------
    # load model
    # --------------------------------
    model, model_name, data_range, tile = select_model(args, device)
    logger.info(model_name)

    # if model not in results:
    if True:
        # --------------------------------
        # restore image
        # --------------------------------

        if args.hybrid_test:
            # inference on the DIV2K and LSDIR test set
            valid_results = run(model, model_name, data_range, tile, logger, device, args, mode="hybrid_test")
            # record PSNR, runtime
            results[model_name] = valid_results
        else:
            # inference on the validation set
            valid_results = run(model, model_name, data_range, tile, logger, device, args, mode="valid")
            # record PSNR, runtime
            results[model_name] = valid_results

            if args.include_test:
                # inference on the test set
                test_results = run(model, model_name, data_range, tile, logger, device, args, mode="test")
                results[model_name].update(test_results)

        input_dim = (3, 256, 256)  # set the input dimension
        activations, num_conv = get_model_activation(model, input_dim)
        activations = activations / 10 ** 6
        logger.info("{:>16s} : {:<.4f} [M]".format("#Activations", activations))
        logger.info("{:>16s} : {:<d}".format("#Conv2d", num_conv))

        flops = get_model_flops(model, input_dim, False)
        flops = flops / 10 ** 9
        logger.info("{:>16s} : {:<.4f} [G]".format("FLOPs", flops))

        num_parameters = sum(map(lambda x: x.numel(), model.parameters()))
        num_parameters = num_parameters / 10 ** 6
        logger.info("{:>16s} : {:<.4f} [M]".format("#Params", num_parameters))
        results[model_name].update(
            {"activations": activations, "num_conv": num_conv, "flops": flops, "num_parameters": num_parameters})

        with open(json_dir, "w") as f:
            json.dump(results, f)
    if args.include_test:
        fmt = "{:20s}\t{:10s}\t{:10s}\t{:14s}\t{:14s}\t{:14s}\t{:10s}\t{:10s}\t{:8s}\t{:8s}\t{:8s}\n"
        s = fmt.format("Model", "Val PSNR", "Test PSNR", "Val Time [ms]", "Test Time [ms]", "Ave Time [ms]",
                       "Params [M]", "FLOPs [G]", "Acts [M]", "Mem [M]", "Conv")
    else:
        fmt = "{:20s}\t{:10s}\t{:14s}\t{:10s}\t{:10s}\t{:8s}\t{:8s}\t{:8s}\n"
        s = fmt.format("Model", "Val PSNR", "Val Time [ms]", "Params [M]", "FLOPs [G]", "Acts [M]", "Mem [M]", "Conv")
    for k, v in results.items():
        # print(v.keys())
        if args.hybrid_test:
            val_psnr = f"{v['hybrid_test_ave_psnr']:2.2f}"
            val_time = f"{v['hybrid_test_ave_runtime']:3.2f}"
            mem = f"{v['hybrid_test_memory']:2.2f}"
        else:
            val_psnr = f"{v['valid_ave_psnr']:2.2f}"
            val_time = f"{v['valid_ave_runtime']:3.2f}"
            mem = f"{v['valid_memory']:2.2f}"
        num_param = f"{v['num_parameters']:2.3f}"
        flops = f"{v['flops']:2.2f}"
        acts = f"{v['activations']:2.2f}"
        conv = f"{v['num_conv']:4d}"
        if args.include_test:
            # from IPython import embed; embed()
            test_psnr = f"{v['test_ave_psnr']:2.2f}"
            test_time = f"{v['test_ave_runtime']:3.2f}"
            ave_time = f"{(v['valid_ave_runtime'] + v['test_ave_runtime']) / 2:3.2f}"
            s += fmt.format(k, val_psnr, test_psnr, val_time, test_time, ave_time, num_param, flops, acts, mem, conv)
        else:
            s += fmt.format(k, val_psnr, val_time, num_param, flops, acts, mem, conv)
    with open(os.path.join(os.getcwd(), 'results.txt'), "w") as f:
        f.write(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("NTIRE2025-Dn50")
    parser.add_argument("--data_dir", default="./NTIRE2025_Challenge/input", type=str)
    parser.add_argument("--save_dir", default="./NTIRE2025_Challenge/results", type=str)
    parser.add_argument("--model_id", default=0, type=int)
    parser.add_argument("--include_test", action="store_true", help="Inference on the DIV2K test set")
    parser.add_argument("--hybrid_test", action="store_true", help="Hybrid test on DIV2K and LSDIR test set")
    parser.add_argument("--ssim", action="store_true", help="Calculate SSIM")

    args = parser.parse_args()
    pprint(args)

    main(args)
