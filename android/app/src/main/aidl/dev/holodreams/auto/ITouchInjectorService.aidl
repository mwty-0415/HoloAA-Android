package dev.holodreams.auto;

interface ITouchInjectorService {
    boolean dispatchBatch(in byte[] packedOps, int captureWidth, int captureHeight, int displayWidth, int displayHeight);
    void releaseAll();
    boolean isAlive();
    void destroy();
}
