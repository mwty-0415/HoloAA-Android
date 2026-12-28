# Keep Shizuku UserService and Chaquopy bridge classes
-keep class dev.holoaa.app.shizuku.TouchInjectorService { *; }
-keep class dev.holoaa.app.ITouchInjectorService** { *; }
-keep class dev.holoaa.app.bridge.AndroidHostBridge { *; }
-keep class dev.holoaa.app.ocr.AndroidOnnxOcrRunner { *; }
-keep class ai.onnxruntime.** { *; }
-keep class rikka.shizuku.** { *; }
-keep class org.lsposed.hiddenapibypass.** { *; }
