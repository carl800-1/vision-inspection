# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['ring_inspector_v2.py'],
    pathex=[],
    binaries=[],
    datas=[('demo_images', 'demo_images'), ('app_icon.ico', '.'), ('C:/Users/Chenzhichao/AppData/Roaming/Python/Python313/site-packages/hik_camera/MvCameraNode-CH.csv', 'hik_camera')],
    hiddenimports=['hik_camera', 'boxx', 'vision_app', 'vision_app.demo_flow',
                   'vision_app.auto_flow', 'vision_app.photo_queue',
                   'vision_app.judge_worker', 'vision_app.camera',
                   'vision_app.detectors', 'vision_app.imageio', 'vision_app.model'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='RingInspector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['app_icon.ico'],
)
