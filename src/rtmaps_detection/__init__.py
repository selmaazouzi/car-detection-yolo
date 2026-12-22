# src/rtmaps_detection/__init__.py

__all__ = [
    'rtmaps_python',
    'RGBTo32bitInt',
    'YawSpeedDistRegressor_ConvNeXtSmall',
    'YawSpeedDistRegressor_ConvNeXtTiny',
    'YawSpeedDistRegressor_EfficientNetB0',
    'YawSpeedDistRegressor_EfficientNetB1',
    'YawSpeedDistRegressor_MobileNetV2',
    'YawSpeedDistRegressor_MobileNetV3Small',
    'YawSpeedDistRegressor_ResNet18',
]

_lazy_modules = {
    'rtmaps_python': ('inference_yaw_speed_distance', 'rtmaps_python'),
    'RGBTo32bitInt': ('inference_yaw_speed_distance', 'RGBTo32bitInt'),
    'YawSpeedDistRegressor_ConvNeXtSmall': ('models_yaw_speed_distance', 'YawSpeedDistRegressor_ConvNeXtSmall'),
    'YawSpeedDistRegressor_ConvNeXtTiny': ('models_yaw_speed_distance', 'YawSpeedDistRegressor_ConvNeXtTiny'),
    'YawSpeedDistRegressor_EfficientNetB0': ('models_yaw_speed_distance', 'YawSpeedDistRegressor_EfficientNetB0'),
    'YawSpeedDistRegressor_EfficientNetB1': ('models_yaw_speed_distance', 'YawSpeedDistRegressor_EfficientNetB1'),
    'YawSpeedDistRegressor_MobileNetV2': ('models_yaw_speed_distance', 'YawSpeedDistRegressor_MobileNetV2'),
    'YawSpeedDistRegressor_MobileNetV3Small': ('models_yaw_speed_distance', 'YawSpeedDistRegressor_MobileNetV3Small'),
    'YawSpeedDistRegressor_ResNet18': ('models_yaw_speed_distance', 'YawSpeedDistRegressor_ResNet18'),
}


def __getattr__(name):
    if name in _lazy_modules:
        module_name, attr_name = _lazy_modules[name]
        module = __import__(f".{module_name}", globals(), locals(), [attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__} has no attribute {name}")
