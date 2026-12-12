import argparse
import cv2
import torch
import numpy as np

import torchvision.transforms as transforms
from PIL import Image

from model.model_culane import parsingNet
from utils.config import Config


# ==============================
# 参数
# ==============================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "config",
        help="config file"
    )

    parser.add_argument(
        "--test_model",
        required=True,
        help="model weight"
    )

    parser.add_argument(
        "--video_path",
        default="example.mp4"
    )

    parser.add_argument(
        "--output_path",
        default="output.mp4"
    )

    return parser.parse_args()


def build_model(cfg, model_path):


    net = parsingNet(
        pretrained=False,
        backbone=cfg.backbone,
        size=(
            cfg.train_height,
            cfg.train_width
        ),

        num_grid_row=cfg.num_cell_row,
        num_cls_row=cfg.num_row,

        num_grid_col=cfg.num_cell_col,
        num_cls_col=cfg.num_col,

        num_lane_on_row=cfg.num_lanes,
        num_lane_on_col=cfg.num_lanes,

        use_aux=False
    )


    print(
        "Loading model:",
        model_path
    )


    state_dict=torch.load(
        model_path,
        map_location="cpu"
    )


    if "model" in state_dict:
        state_dict=state_dict["model"]


    compatible={}


    for k,v in state_dict.items():

        if k.startswith("module."):

            compatible[k[7:]]=v

        else:

            compatible[k]=v


    missing, unexpected = net.load_state_dict(
        compatible,
        strict=False
    )


    print(
        "missing:",
        len(missing)
    )

    print(
        "unexpected:",
        len(unexpected)
    )


    net.cuda()
    net.eval()


    return net


# ==============================
# 图像预处理
# ==============================

def build_transform(cfg):

    transform = transforms.Compose([

        transforms.Resize(
            (
                cfg.train_height,
                cfg.train_width
            )
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            (0.485,0.456,0.406),
            (0.229,0.224,0.225)
        )
    ])


    return transform

# ==========================================================
# UFLDv2 官方 decode
# 修改为适配视频crop后的坐标映射
# ==========================================================

def pred2coords(
        pred,
        cfg,
        img_w,
        img_h,
        crop_ymin
):

    coords=[]

    loc_row = pred['loc_row'][0].cpu()
    loc_col = pred['loc_col'][0].cpu()

    exist_row = pred['exist_row'][0].cpu()
    exist_col = pred['exist_col'][0].cpu()


    # row lane
    for lane_idx in range(cfg.num_lanes):

        lane=[]

        valid = exist_row[1,:,lane_idx]

        if valid.sum() > cfg.num_row/2:

            for k in range(cfg.num_row):

                if valid[k]:

                    prob=torch.softmax(
                        loc_row[:,k,lane_idx],
                        dim=0
                    )

                    grid=torch.arange(
                        cfg.num_cell_row
                    )

                    x=(prob*grid).sum()

                    x = (
                        x /
                        (cfg.num_cell_row-1)
                        *
                        img_w
                    )


                    # 关键修改
                    y = (
                        cfg.row_anchor[k]
                        *
                        (img_h-crop_ymin)
                        +
                        crop_ymin
                    )


                    lane.append(
                        (
                            int(x),
                            int(y)
                        )
                    )

        if lane:
            coords.append(lane)



    # col lane

    for lane_idx in range(cfg.num_lanes):

        lane=[]

        valid = exist_col[1,:,lane_idx]


        if valid.sum()>cfg.num_col/4:

            for k in range(cfg.num_col):

                if valid[k]:

                    prob=torch.softmax(
                        loc_col[:,k,lane_idx],
                        dim=0
                    )

                    grid=torch.arange(
                        cfg.num_cell_col
                    )


                    y=(prob*grid).sum()


                    y = (
                        y /
                        (cfg.num_cell_col-1)
                        *
                        (img_h-crop_ymin)
                        +
                        crop_ymin
                    )


                    x = (
                        cfg.col_anchor[k]
                        *
                        img_w
                    )


                    lane.append(
                        (
                            int(x),
                            int(y)
                        )
                    )


        if lane:
            coords.append(lane)


    return coords

# ==========================================================
# main
# ==========================================================

def main():

    args=parse_args()


    cfg=Config.fromfile(
        args.config
    )

    # ==============================
    # generate anchor
    # ==============================

    if cfg.dataset == "CULane":

        cfg.row_anchor = np.linspace(
            0.42,
            1,
            cfg.num_row
        )

        cfg.col_anchor = np.linspace(
            0,
            1,
            cfg.num_col
        )

    # --------------------------
    # 模型
    # --------------------------

    net=build_model(
        cfg,
        args.test_model
    )


    # --------------------------
    # transform
    # --------------------------

    img_transform=build_transform(cfg)



    # --------------------------
    # 视频
    # --------------------------

    cap=cv2.VideoCapture(
        args.video_path
    )


    if not cap.isOpened():

        raise RuntimeError(
            "Cannot open video:"
            +args.video_path
        )


    fps=cap.get(
        cv2.CAP_PROP_FPS
    )

    width=int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height=int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )



    print(
        "Video:",
        width,
        height,
        fps
    )



    fourcc=cv2.VideoWriter_fourcc(
        *"mp4v"
    )


    out=cv2.VideoWriter(

        args.output_path,

        fourcc,

        fps,

        (
            width,
            height
        )

    )



    # ======================================================
    # CULane crop
    #
    # 原图:
    #
    #      ----------------
    #
    #
    #
    #      crop_ymin
    #      ----------------
    #      network输入区域
    #
    # ======================================================


    crop_ymin=int(
        height *
        cfg.crop_ratio
    )


    print(
        "crop_ymin:",
        crop_ymin
    )



    frame_id=0



    with torch.no_grad():


        while True:


            ret, frame=cap.read()


            if not ret:

                break



            frame_id+=1



            vis=frame.copy()



            # --------------------------
            # crop道路区域
            # --------------------------

            crop_img=frame[
                crop_ymin:,
                :
            ]



            crop_img=cv2.cvtColor(
                crop_img,
                cv2.COLOR_BGR2RGB
            )



            pil_img=Image.fromarray(
                crop_img
            )



            input_tensor=img_transform(
                pil_img
            )



            input_tensor=input_tensor.unsqueeze(0)

            input_tensor=input_tensor.cuda()



            # --------------------------
            # inference
            # --------------------------

            pred=net(
                input_tensor
            )



            if frame_id==1:

                print(
                    "Prediction keys:"
                )

                print(
                    pred.keys()
                )

                for k,v in pred.items():

                    print(
                        k,
                        v.shape
                    )



            # --------------------------
            # decode
            # --------------------------

            lanes=pred2coords(
                pred,
                cfg,
                width,
                height,
                crop_ymin
            )



            # --------------------------
            # draw
            # --------------------------

            for lane in lanes:


                for i in range(
                    len(lane)-1
                ):


                    cv2.line(

                        vis,

                        lane[i],

                        lane[i+1],

                        (
                            0,
                            255,
                            0
                        ),

                        5

                    )



            # FPS显示

            cv2.putText(

                vis,

                f"frame:{frame_id}",

                (
                    30,
                    50
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                1,

                (
                    0,
                    0,
                    255
                ),

                2

            )


            out.write(
                vis
            )


            if frame_id%100==0:

                print(
                    "processed:",
                    frame_id
                )



    cap.release()

    out.release()



    print(
        "Finished:",
        args.output_path
    )



if __name__=="__main__":

    main()