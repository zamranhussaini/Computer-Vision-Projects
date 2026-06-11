#include <frame_queue.h>

FrameQueue::FrameQueue(size_t max_size)
    : max_size(max_size), closed(false) {}

FrameQueue::~FrameQueue() 
{
    close();
}

bool FrameQueue::push(const cv::Mat& frame) 
{
    std::unique_lock<std::mutex> unique_l(mtx); //ensures only one thread can be modified at a time
    
    //max_size is 0 - cant push
    if (max_size == 0) {
        return false;
    }
    
    //is queue closhed?
    if (closed) 
    {
        return false;
    }
    
    //while q is full wait
    cv_push.wait(unique_l, [this]() 
    {
        return q.size() < max_size || closed;
    });
    
    //check if still closed after wait
    if (closed) 
    {
        return false;
    }
    
    //add frame to queue
    q.push(frame);
    
    //notify waiting pop threads
    cv_pop.notify_one();
    
    return true;
}

bool FrameQueue::pop(cv::Mat& frame) {
    std::unique_lock<std::mutex> unique_l(mtx);
    
    //wait while q is empty and not closed
    cv_pop.wait(unique_l, [this]() 
    {
        return !q.empty() || closed;
    });
    
    //return false if q empty && closed
    if (q.empty()) {
        return false;
    }
    
    //get frame
    frame = q.front();
    q.pop();
    
    //notify waiting push thread
    cv_push.notify_one();
    
    return true;
}

bool FrameQueue::empty() const {
    std::lock_guard<std::mutex> l_guard(mtx);
    return q.empty();
}

size_t FrameQueue::size() const {
    std::lock_guard<std::mutex> l_guard(mtx);
    return q.size();
}

void FrameQueue::close() {
    std::lock_guard<std::mutex> l_guard(mtx);
    closed = true;
    
    //wake all waiting threads
    cv_push.notify_all();
    cv_pop.notify_all();
}

bool FrameQueue::isClosed() const {
    std::lock_guard<std::mutex> l_guard(mtx);
    return closed;
}