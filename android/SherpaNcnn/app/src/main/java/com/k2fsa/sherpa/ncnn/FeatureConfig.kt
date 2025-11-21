package com.k2fsa.sherpa.ncnn

data class FeatureConfig(
    var sampleRate: Int = 16000,
    var featureDim: Int = 80,
    var dither: Float = 0.0f,
)

fun getFeatureConfig(sampleRate: Int, featureDim: Int, dither: Float = 0.0f): FeatureConfig {
    return FeatureConfig(sampleRate = sampleRate, featureDim = featureDim, dither = dither)
}

/**
 * Minimal recognizer config mirroring the SenseVoice sample: we only need a path inside
 * assets (the directory or archive that contains the model) and a language hint.
 */
//data class OfflineRecognizerConfig(
//    val modelPath: String,
//    val language: String = "auto",
//)

