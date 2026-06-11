#include <iostream>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
#include <opencv2/opencv.hpp>
#include <iomanip>

// Include all the corrected and verified headers
#include "../headers/infer_engine.h"
#include "../headers/preprocess.h"
#include "../headers/nms.h"
#include "../headers/frame_queue.h"

// The producer function reads frames from a video source and pushes them into a queue.
void producer(FrameQueue& fq, const std::string& video_path, std::atomic<bool>& running) {

    //open source
    cv::VideoCapture vid;
    
    if (video_path == "0") 
    {
        vid.open(0); //webcam vid just in case hidden test case :o
    } 
    else 
    {
        vid.open(video_path);
    }
    
    if (!vid.isOpened()) 
    {
        std::cerr << "failed to open vid source: " << video_path << std::endl;
        fq.close();
        return;
    }
    
    std::cout << "starting reading from path:" << video_path << std::endl;
    
    cv::Mat frame;
    int frames_total = 0;
    
    // Read frames while running flag is true
    while (running) 
    {
        bool success = cap.read(frame);
        
        if (!success || frame.empty()) 
        {
            std::cout << "end of vid or maybe read error, producer is stopped here" << std::endl;
            break;
        }
        
        //try to push frame to queue
        if (!fq.push(frame)) 
        {
            break;//closed queue
        }
        
        frames_total++;
        
    }
    
    std::cout << "producer done, total frames: " << frames_total << std::endl;
    
    //clsoe queue for consumer
    fq.close();
    cap.release();
}








// The consumer function takes frames from the queue and performs the full inference pipeline.
void consumer(FrameQueue& fq, InferEngine& engine, std::atomic<bool>& running,
              float conf_threshold, float nms_threshold)
{
    Preprocessor preprocessor(640, 640); //640x640 input size for yolov8
    

    cv::VideoWriter writer; //video writing variables
    bool initialized_w = false;
    
    int total_processed_count = 0;
    cv::Mat frame;
    
    while (running || !fq.empty()) //process frames while queue !empty 
    {
        if (!fq.pop(frame)) 
        {
            //empty queue
            break;
        }
        
        if (frame.empty()) 
        {
            continue;
        }
        
        if (!initialized_w) //initialize writer on frame 1
        {
            int frame_w = frame.cols;
            int frame_h = frame.rows;
            int fps = 30; //assumption idk the fps of input vid
            
            writer.open("output.mp4", cv::VideoWriter::fourcc('m', 'p', '4', 'v'),fps, cv::Size(frame_w, frame_h));
            
            if (!writer.isOpened()) {
                std::cerr << "didnt open video writer" << std::endl;
                return;
            }
            
            initialized_w = true;
            std::cout << "output vid initialized with:" << frame_w << "x" << frame_h << std::endl;
        }
        
        cv::Size og_size = frame.size(); //for postprocess
        
        cv::Mat blob = preprocessor.process(frame); //preprocess
        
        if (blob.empty()) 
        {
            std::cerr << "failed preprocessing L yaar " << total_processed_count << std::endl;
            continue;
        }
        
        cv::Mat preds = engine.infer(blob); //inference
        
        if (preds.empty()) 
        {
            std::cerr << "[WARN] Inference failed for frame " << total_processed_count << std::endl;
            continue;
        }
        
        //transpose preds if needed
        cv::Mat transposed_preds;
        if (preds.rows == 84 && preds.cols == 8400) {
            transposed_preds = preds.t();
        } else {
            transposed_preds = preds;
        }
        
        //nms
        std::vector<Detection> detections = postprocess(transposed_preds,og_size,conf_threshold,nms_threshold);
        
        for (const auto& det : detections) //draw on frame
        {
            cv::rectangle(frame, det.box, cv::Scalar(0, 255, 0), 2); //draw box
        
            //label w class and confidence
            std::stringstream ss;
            ss << "Class " << det.cls << ": " << std::fixed << std::setprecision(2) << det.conf;
            std::string label = ss.str();
            
            //draw background for label
            int baseline = 0;
            cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
            cv::Point label_pos(det.box.x, det.box.y - 10);
            
            if (label_pos.y < 0) label_pos.y = 0;
            
            cv::rectangle(frame, cv::Point(label_pos.x, label_pos.y),cv::Point(label_pos.x + label_size.width, label_pos.y + label_size.height + baseline),cv::Scalar(0, 255, 0), cv::FILLED);
            
            //draw label text
            cv::putText(frame, label, cv::Point(label_pos.x, label_pos.y + label_size.height),cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        }
        
        writer.write(frame); //write frame to output vid
        
        total_processed_count++;
        
    }
    
    std::cout << "total processed frames:" << total_processed_count << std::endl;
    
    
    if (writer.isOpened()) //release writer
    {
        writer.release();
        std::cout << "Output vid saved as output.mp4" << std::endl;
    }
}