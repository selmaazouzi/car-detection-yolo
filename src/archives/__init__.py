import sys

__all__ = [
    # --- Cropped ---
    'rtmaps_python_cropped',
    'RGBTo32bitInt_img',
    'YawSpeedRegressor_img_ConvNeXtSmall',
    'YawSpeedRegressor_img_ConvNeXtTiny',
    'YawSpeedRegressor_img_EfficientNetB0',
    'YawSpeedRegressor_img_EfficientNetB1',
    'YawSpeedRegressor_img_MobileNetV2',
    'YawSpeedRegressor_img_MobileNetV3Small',
    'YawSpeedRegressor_img_ResNet18',
    'YawSpeedDataset_img',
    'custom_loss_img',
    'train_one_epoch_img',
    'validate_img',
    'get_model_class_img',
    'inferences_img',

    # --- Img bbox yaw speed ---
    'rtmaps_python',
    'RGBTo32bitInt',
    'YawSpeedRegressor_ConvNeXtSmall',
    'YawSpeedRegressor_ConvNeXtTiny',
    'YawSpeedRegressor_EfficientNetB0',
    'YawSpeedRegressor_EfficientNetB1',
    'YawSpeedRegressor_MobileNetV2',
    'YawSpeedRegressor_MobileNetV3Small',
    'YawSpeedRegressor_ResNet18',
    'YawSpeedDataset',
    'custom_loss',
    'train_one_epoch',
    'validate',
    'get_model_class',
    'inferences',
    'find_models',
    'load_model_from_best',
    'predict_and_save',
    'taille_sort_key',
    'preprocess_for_yawspeed',
]

if "sphinx" in sys.modules:
    # --- Imports explicites pour Sphinx ---
    from .inferences_cropped.inference_yolo_yaw_cropped import RGBTo32bitInt_img, rtmaps_python_cropped
    from .inferences_cropped.models_yaw_cropped import (
        YawSpeedRegressor_img_ConvNeXtSmall,
        YawSpeedRegressor_img_ConvNeXtTiny,
        YawSpeedRegressor_img_EfficientNetB0,
        YawSpeedRegressor_img_EfficientNetB1,
        YawSpeedRegressor_img_MobileNetV2,
        YawSpeedRegressor_img_MobileNetV3Small,
        YawSpeedRegressor_img_ResNet18,
    )
    from .inferences_cropped.train_yaw_speed_cropped import (
        YawSpeedDataset_img,
        custom_loss_img,
        train_one_epoch_img,
        validate_img,
        get_model_class_img,
        inferences_img,
    )

    from .inferences_img_bbox_yaw_speed.inference_yolo_yaw_img_bbox import RGBTo32bitInt, rtmaps_python
    from .inferences_img_bbox_yaw_speed.models_yaw_img_bbox import (
        YawSpeedRegressor_ConvNeXtSmall,
        YawSpeedRegressor_ConvNeXtTiny,
        YawSpeedRegressor_EfficientNetB0,
        YawSpeedRegressor_EfficientNetB1,
        YawSpeedRegressor_MobileNetV2,
        YawSpeedRegressor_MobileNetV3Small,
        YawSpeedRegressor_ResNet18,
    )
    from .inferences_img_bbox_yaw_speed.train_yaw_speed_img_bbox import (
        YawSpeedDataset,
        custom_loss,
        train_one_epoch,
        validate,
        get_model_class,
        inferences,
    )
    from .inferences_img_bbox_yaw_speed.app_predict_img_bbox import load_model_from_best, predict_and_save, taille_sort_key, find_models, preprocess_for_yawspeed
    from .inferences_img_bbox_yaw_speed.generic_inferences_img_bbox import load_yaw_speed_model, preprocess_image, draw_annotations, estimate_distance, process_images

else:
    # --- Lazy loading pour runtime ---
    _lazy_modules = {
        # Cropped
        'rtmaps_python_cropped': ('inferences_cropped.inference_yolo_yaw_cropped', 'rtmaps_python_cropped'),
        'RGBTo32bitInt_img': ('inferences_cropped.inference_yolo_yaw_cropped', 'RGBTo32bitInt_img'),
        'YawSpeedRegressor_img_ConvNeXtSmall': ('inferences_cropped.models_yaw_cropped', 'YawSpeedRegressor_img_ConvNeXtSmall'),
        'YawSpeedRegressor_img_ConvNeXtTiny': ('inferences_cropped.models_yaw_cropped', 'YawSpeedRegressor_img_ConvNeXtTiny'),
        'YawSpeedRegressor_img_EfficientNetB0': ('inferences_cropped.models_yaw_cropped', 'YawSpeedRegressor_img_EfficientNetB0'),
        'YawSpeedRegressor_img_EfficientNetB1': ('inferences_cropped.models_yaw_cropped', 'YawSpeedRegressor_img_EfficientNetB1'),
        'YawSpeedRegressor_img_MobileNetV2': ('inferences_cropped.models_yaw_cropped', 'YawSpeedRegressor_img_MobileNetV2'),
        'YawSpeedRegressor_img_MobileNetV3Small': ('inferences_cropped.models_yaw_cropped', 'YawSpeedRegressor_img_MobileNetV3Small'),
        'YawSpeedRegressor_img_ResNet18': ('inferences_cropped.models_yaw_cropped', 'YawSpeedRegressor_img_ResNet18'),
        'YawSpeedDataset_img': ('inferences_cropped.train_yaw_speed_cropped', 'YawSpeedDataset_img'),
        'custom_loss_img': ('inferences_cropped.train_yaw_speed_cropped', 'custom_loss_img'),
        'train_one_epoch_img': ('inferences_cropped.train_yaw_speed_cropped', 'train_one_epoch_img'),
        'validate_img': ('inferences_cropped.train_yaw_speed_cropped', 'validate_img'),
        'get_model_class_img': ('inferences_cropped.train_yaw_speed_cropped', 'get_model_class_img'),
        'inferences_img': ('inferences_cropped.train_yaw_speed_cropped', 'inferences_img'),

        # Img bbox yaw speed
        'rtmaps_python': ('inferences_img_bbox_yaw_speed.inference_yolo_yaw_img_bbox', 'rtmaps_python'),
        'RGBTo32bitInt': ('inferences_img_bbox_yaw_speed.inference_yolo_yaw_img_bbox', 'RGBTo32bitInt'),
        'YawSpeedRegressor_ConvNeXtSmall': ('inferences_img_bbox_yaw_speed.models_yaw_img_bbox', 'YawSpeedRegressor_ConvNeXtSmall'),
        'YawSpeedRegressor_ConvNeXtTiny': ('inferences_img_bbox_yaw_speed.models_yaw_img_bbox', 'YawSpeedRegressor_ConvNeXtTiny'),
        'YawSpeedRegressor_EfficientNetB0': ('inferences_img_bbox_yaw_speed.models_yaw_img_bbox', 'YawSpeedRegressor_EfficientNetB0'),
        'YawSpeedRegressor_EfficientNetB1': ('inferences_img_bbox_yaw_speed.models_yaw_img_bbox', 'YawSpeedRegressor_EfficientNetB1'),
        'YawSpeedRegressor_MobileNetV2': ('inferences_img_bbox_yaw_speed.models_yaw_img_bbox', 'YawSpeedRegressor_MobileNetV2'),
        'YawSpeedRegressor_MobileNetV3Small': ('inferences_img_bbox_yaw_speed.models_yaw_img_bbox', 'YawSpeedRegressor_MobileNetV3Small'),
        'YawSpeedRegressor_ResNet18': ('inferences_img_bbox_yaw_speed.models_yaw_img_bbox', 'YawSpeedRegressor_ResNet18'),
        'YawSpeedDataset': ('inferences_img_bbox_yaw_speed.train_yaw_speed_img_bbox', 'YawSpeedDataset'),
        'custom_loss': ('inferences_img_bbox_yaw_speed.train_yaw_speed_img_bbox', 'custom_loss'),
        'train_one_epoch': ('inferences_img_bbox_yaw_speed.train_yaw_speed_img_bbox', 'train_one_epoch'),
        'validate': ('inferences_img_bbox_yaw_speed.train_yaw_speed_img_bbox', 'validate'),
        'get_model_class': ('inferences_img_bbox_yaw_speed.train_yaw_speed_img_bbox', 'get_model_class'),
        'inferences': ('inferences_img_bbox_yaw_speed.train_yaw_speed_img_bbox', 'inferences'),
        'find_models': ('inferences_img_bbox_yaw_speed.app_predict_img_bbox', 'find_models'),
        'load_model_from_best': ('inferences_img_bbox_yaw_speed.app_predict_img_bbox', 'load_model_from_best'),
        'predict_and_save': ('inferences_img_bbox_yaw_speed.app_predict_img_bbox', 'predict_and_save'),
        'taille_sort_key': ('inferences_img_bbox_yaw_speed.app_predict_img_bbox', 'taille_sort_key'),
        'preprocess_for_yawspeed': ('inferences_img_bbox_yaw_speed.app_predict_img_bbox', 'preprocess_for_yawspeed'),
    }

    def __getattr__(name):
        if name in _lazy_modules:
            module_name, attr_name = _lazy_modules[name]
            module = __import__(f".{module_name}", globals(), locals(), [attr_name])
            return getattr(module, attr_name)
        raise AttributeError(f"module {__name__} has no attribute {name}")
