
#include <preprocess.h>

Preprocessor::Preprocessor(int input_width, int input_height): input_width_(input_width), input_height_(input_height) {}

cv::Mat Preprocessor::process(const cv::Mat& image) {
    if (image.empty()) {
        return cv::Mat();
    }

    cv::Mat resized_img; //resize the models input
    cv::resize(image, resized_img, cv::Size(input_width_, input_height_));

    cv::Mat normalized; //convert to float and normalize
    resized_img.convertTo(normalized, CV_32F, 1.0 / 255.0);

    cv::Mat rgb; //bgr to rgb
    cv::cvtColor(normalized, rgb, cv::COLOR_BGR2RGB);

    std::vector<cv::Mat> channels(3); //hwc to chw
    cv::split(rgb, channels); //split channels

    int sizes[] = {1, 3, input_height_, input_width_}; //output shape
    cv::Mat blob(4, sizes, CV_32F); //create blobl in nhcw

    for (int channel = 0; channel < 3; channel++) //loop thru channels to copy into blob
    {
        float* info_blob = blob.ptr<float>(0, channel); //ptr to channel info in the bllob
        std::memcpy(info_blob, channels[channel].data, input_height_ * input_width_ * sizeof(float)); //copy channel info
    }

    return blob;
}