import streamlit as st
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo

st.title('Simple Medical Assistant')

st.header('Welcome Doctor! Please upload the image that you wanna work on it ')

st.file_uploader('', type=['jpg', 'jpeg', 'png'])

#Load configuration
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file('COCO-Detection/retinanet_R_101_FPN_3x.yaml'))
cfg.MODEL.WEIGHTS = './model_0002999.pth'
cfg.MODEL.DEVICE = 'cpu'

predictor = DefaultPredictor(cfg)