#include <nms.h>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <opencv2/opencv.hpp>

float computeIoU(const cv::Rect2f& a, const cv::Rect2f& b) 
{
    float x1 = std::max(a.x, b.x); //intersection area calculation
    float y1 = std::max(a.y, b.y);
    float x2 = std::min(a.x + a.width, b.x + b.width);
    float y2 = std::min(a.y + a.height, b.y + b.height);
    
    float intersect_w = std::max(0.0f, x2 - x1);
    float intersect_h = std::max(0.0f, y2 - y1);
    float intersect_A = intersect_w * intersect_h;
    
    //union area
    float area_a = a.width * a.height;
    float area_b = b.width * b.height;
    float union_area = area_a + area_b - intersect_A;
    
    //division by 0 check like in the test cases
    if (union_area <= 0.0f) 
    {
        return 0.0f;
    }
    
    return intersect_A / union_area;
}

std::vector<Detection> postprocess(const cv::Mat& predictions,cv::Size original_image_size,float conf_threshold,float iou_threshold) 
{
    std::vector<Detection> final_detections;
    
    //are preds empty
    if (predictions.empty()) 
    {
        return final_detections;
    }

    //each row is a detection, col 0-3 is a box, but agay walay column are the probabilities
    
    if (predictions.cols < 5) 
    {
        return final_detections;
    }
    
    int det_total = predictions.rows;
    int classes_total = predictions.cols - 4;
    
    //store elements above conf threshold
    std::vector<Detection> above_thresh;
    
    for (int i = 0; i < det_total; i++) 
    {
        float x1 = predictions.at<float>(i, 0);        //bounding box coordis
        float y1 = predictions.at<float>(i, 1);
        float x2 = predictions.at<float>(i, 2);
        float y2 = predictions.at<float>(i, 3);
        
        // class w highest score
        float highest_class_score = 0.0f;
        int highest_class_id = 0;
        
        for (int class_ = 0; class_ < classes_total; class_++) 
        {
            float score = predictions.at<float>(i, 4 + class_);
            if (score > highest_class_score) 
            {
                highest_class_score = score;
                highest_class_id = class_;
            }
        }
        
        //filter by cnf thresh
        if (highest_class_score < conf_threshold) 
        {
            continue;
        }
        
        // x1,y1,x2,y2 to x,y,w,h format 
        float x = x1;
        float y = y1;
        float w = x2 - x1;
        float h = y2 - y1;
        
        // create detection object
        Detection detection;
        detection.box = cv::Rect2f(x, y, w, h);
        detection.conf = highest_class_score;
        detection.cls = highest_class_id;
        
        above_thresh.push_back(detection);
    }
    
    
    //???? what now







    //classwise nms
    //grp det by class
    std::vector<std::vector<Detection>> detections_by_class(classes_total);
    
    for (size_t i = 0; i < above_thresh.size(); i++) 
    {
        detections_by_class[above_thresh[i].cls].push_back(above_thresh[i]);
    }
    
    //nms applied separately for each class ------ ts takes a long time i think need to optimize
    for (int class_id = 0; class_id < classes_total; class_id++) 
    {
        std::vector<Detection>& class_detections = detections_by_class[class_id];
        
        if (class_detections.empty()) 
        {
            continue;
        }
        
        //descending confidence
        std::sort(class_detections.begin(), class_detections.end(),[](const Detection& a, const Detection& b) {
                      return a.conf > b.conf;
                  });
        
        //nms algorithm
        std::vector<bool> supressed_vec(class_detections.size(), false);
        
        for (size_t i = 0; i < class_detections.size(); i++) 
        {
            if (supressed_vec[i]) 
            {
                continue;
            }
            
            //push this detection
            final_detections.push_back(class_detections[i]);
            
            //suppress overlapping detects
            for (size_t j = i + 1; j < class_detections.size(); j++) 
            {
                if (supressed_vec[j]) 
                {
                    continue;
                }
                
                float iou = computeIoU(class_detections[i].box, class_detections[j].box);
                
                if (iou > iou_threshold) 
                {
                    supressed_vec[j] = true;
                }
            }
        }
    }
    
    return final_detections;
}