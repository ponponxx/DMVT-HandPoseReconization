from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .dmvsdk_loader import load_dmvsdk


@dataclass
class CapturePaths:
    pcd_path: Path
    color_path: Path


class CameraCaptureService:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def capture(self) -> CapturePaths:
        DmvSDK = None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pcd_path = self.output_dir / f"capture_{stamp}.pcd"
        color_path = self.output_dir / f"capture_{stamp}.bmp"

        DmvSDK = load_dmvsdk()
        system = DmvSDK.DcSystemCreate()
        image_buffer = None
        raw_color = None
        raw_point_cloud = None
        color_cloud = None
        data_stream = None
        device = None

        try:
            device = DmvSDK.DcSystemGetDevice(system, DmvSDK.DcDeviceModelNameHint("DMV-TM"))
            if device is None:
                device = DmvSDK.DcSystemGetDevice(system, None)
            if device is None:
                raise RuntimeError("No DMV camera detected.")

            DmvSDK.DcDeviceOpen(device, DmvSDK.DC_DEVICE_ACCESS_TYPE_CONTROL)
            self._setup_trigger_and_components(DmvSDK, device)

            data_stream = DmvSDK.DcDeviceGetDataStream(device, 0)
            for _ in range(4):
                buffer = DmvSDK.DcDataStreamAllocAndAnnounceBuffer(data_stream)
                DmvSDK.DcDataStreamQueueBuffer(data_stream, buffer)

            trigger_node = self._get_trigger_node(DmvSDK, device)

            DmvSDK.DcDataStreamStartAcquisition(data_stream)
            DmvSDK.DcCommandNodeExecute(trigger_node)
            image_buffer = DmvSDK.DcDataStreamGetFilledBuffer(data_stream, 3000)

            if DmvSDK.DcBufferIsComplete(image_buffer) is False:
                raise RuntimeError("Camera capture failed: incomplete buffer.")

            image = DmvSDK.DcBufferGetImage(image_buffer)
            info = DmvSDK.DcDeviceGetComponentInfo(device)

            raw_color = DmvSDK.DcImageCreate()
            raw_point_cloud = DmvSDK.DcImageCreate()
            color_cloud = DmvSDK.DcImageCreate()

            has_color = False
            has_range = False
            for index in range(info.count):
                component = DmvSDK.component_info_getitem(info.component, index)
                if component.name == "RGB":
                    DmvSDK.DcImageGetComponent(image, info, index, raw_color)
                    has_color = True
                elif component.name == "Range":
                    DmvSDK.DcImageGetComponent(image, info, index, raw_point_cloud)
                    has_range = True

            if not has_color:
                raise RuntimeError("Camera did not return RGB component.")
            if not has_range:
                raise RuntimeError("Camera did not return Range component.")

            # Align RGB onto the range sensor coordinate system, so the generated PCD has
            # directly aligned XYZ + color data for (v, u) lookup.
            DmvSDK.DcDeviceAlignColoredTofPointCloud(
                device,
                raw_color,
                raw_point_cloud,
                DmvSDK.DC_IMAGE_ALIGN_TARGET_RANGE,
                color_cloud,
            )

            DmvSDK.DcImageSave(color_cloud, str(pcd_path), DmvSDK.DC_IMAGE_FORMAT_ASCII_PCD)
            DmvSDK.DcImageSave(raw_color, str(color_path), DmvSDK.DC_IMAGE_FORMAT_BITMAP)

            return CapturePaths(pcd_path=pcd_path, color_path=color_path)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"DMV capture failed: {exc}") from exc
        finally:
            if image_buffer is not None:
                try:
                    DmvSDK.DcBufferRevoke(image_buffer)
                except Exception:
                    pass
            if data_stream is not None:
                try:
                    DmvSDK.DcDataStreamStopAcquisition(data_stream, True)
                except Exception:
                    pass
            for image_handle in (raw_color, raw_point_cloud, color_cloud):
                if image_handle is not None:
                    try:
                        DmvSDK.DcImageDestroy(image_handle)
                    except Exception:
                        pass
            if device is not None:
                try:
                    DmvSDK.DcDeviceClose(device)
                except Exception:
                    pass
            if DmvSDK is not None:
                try:
                    DmvSDK.DcSystemDestroy(system)
                except Exception:
                    pass

    def _setup_trigger_and_components(self, DmvSDK, device) -> None:
        nodelist = DmvSDK.DcDeviceGetRemoteNodeList(device)
        DmvSDK.DcNodeListSetValue(nodelist, "AcquisitionMode", "Continuous")
        DmvSDK.DcNodeListSetSelectedValue(nodelist, "TriggerSelector", "", "TriggerMode", "Off")

        for selector in ("FrameStart", "FrameBurstStart"):
            try:
                DmvSDK.DcNodeListSetValue(nodelist, "TriggerSelector", selector)
                DmvSDK.DcNodeListSetValue(nodelist, "TriggerMode", "On")
                DmvSDK.DcNodeListSetValue(nodelist, "TriggerSource", "Software")
                break
            except RuntimeError:
                continue

        DmvSDK.DcDeviceSetComponent(
            device,
            DmvSDK.DC_COMPONENT_TYPE_RANGE_CALIBRATED_ABC_GRID,
            DmvSDK.DC_COMPONENT_FORMAT_16,
        )
        DmvSDK.DcDeviceSetComponent(
            device,
            DmvSDK.DC_COMPONENT_TYPE_RGB,
            DmvSDK.DC_COMPONENT_FORMAT_8,
        )

    def _get_trigger_node(self, DmvSDK, device):
        nodelist = DmvSDK.DcDeviceGetRemoteNodeList(device)
        node = DmvSDK.DcNodeListGetNode(nodelist, "TriggerSoftware")
        return DmvSDK.DcNodeCastToCommandNode(node)
