#include <iostream>
#include <string>
#include <thread>
#include <atomic>
#include <csignal>
#include "../headers/infer_engine.h"
#include "../headers/frame_queue.h"

// --- Global Running Flag and Signal Handler ---
// This flag is shared between main, the producer, and the consumer.
std::atomic<bool> running(true);

void signalHandler(int signum) {
    std::cout << "\n[INFO] Received signal " << signum << ". Shutting down gracefully..." << std::endl;
    running = false;
}

extern void producer(FrameQueue& fq, const std::string& video_path, std::atomic<bool>& running);

extern void consumer(FrameQueue& fq, InferEngine& engine, std::atomic<bool>& running,
                    float conf_threshold, float nms_threshold);

// --- Argument Parser and Main Execution Logic ---
void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " --model <path> [options]\n\n"
              << "A multi-threaded YOLOv8 object detection application.\n\n"
              << "Required Arguments:\n"
              << "  --model <path>     Path to the ONNX model file.\n\n"
              << "Optional Arguments:\n"
              << "  --video <path>     Path to video file or '0' for webcam. (Default: 0)\n"
              << "  --conf <float>     Confidence threshold for detections. (Default: 0.25)\n"
              << "  --nms <float>      NMS IoU threshold for filtering boxes. (Default: 0.45)\n"
              << "  --queue-size <int> Max number of frames to buffer. (Default: 24)\n"
              << "  --help             Show this help message.\n";
}

int main(int argc, char** argv) {
    // Set up signal handling for graceful shutdown (Ctrl+C).
    signal(SIGINT, signalHandler);
    signal(SIGTERM, signalHandler);

    // Default parameters
    std::string model_path, video_path = "0";
    float conf_threshold = 0.25f, nms_threshold = 0.45f;
    size_t queue_size = 24;

    // Parse command-line arguments
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--video" && i + 1 < argc) video_path = argv[++i];
        else if (arg == "--conf" && i + 1 < argc) conf_threshold = std::stof(argv[++i]);
        else if (arg == "--nms" && i + 1 < argc) nms_threshold = std::stof(argv[++i]);
        else if (arg == "--queue-size" && i + 1 < argc) queue_size = std::stoul(argv[++i]);
        else if (arg == "--help") { printUsage(argv[0]); return 0; }
    }




    //argument validations
    if (model_path.empty()) 
    {
        std::cerr << "pls add model path" << std::endl;
        printUsage(argv[0]);
        //return
        return 1;
    }

    //for debugging
    // std::cout << "Model: " << model_path << std::endl;
    // std::cout << "Video: " << video_path << std::endl;
    // std::cout << "Confidence threshold: " << conf_threshold << std::endl;
    // std::cout << "NMS threshold: " << nms_threshold << std::endl;
    // std::cout << "Queue size: " << queue_size << std::endl;

    //inf_engine intializaiton
    InferEngine infer_eng;
    try 
    {
        if (!infer_eng.loadModel(model_path)) 
        {
            std::cerr << "couldnt load model " << model_path << std::endl;
            return 1;
        }
    } 
    catch (const std::exception& e)  //error handling for test case
    {
        std::cerr << "couldnt load model (error num 2):" << e.what() << std::endl;
        return 1;
    }

    FrameQueue frame_queue(queue_size); //make frame queue
    std::thread producer_thread(producer, std::ref(frame_queue), std::cref(video_path), std::ref(running)); //start prod thread
    std::thread consumer_thread(consumer, std::ref(frame_queue), std::ref(infer_eng), std::ref(running),conf_threshold, nms_threshold);//starting cons thread

    
    producer_thread.join(); //wait for both threads to complete
    consumer_thread.join();

    std::cout << "\noutput saved: output.mp4\n" << std::endl;

    return 0;
}