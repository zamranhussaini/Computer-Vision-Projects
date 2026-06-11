#include <infer_engine.h>
#include <filesystem>
#include <stdexcept>

InferEngine::InferEngine() : env_(ORT_LOGGING_LEVEL_WARNING, "InferEngine") {}

InferEngine::InferEngine(const std::string& model_path) : env_(ORT_LOGGING_LEVEL_WARNING, "InferEngine") {
    if (!loadModel(model_path)) {
        throw std::runtime_error("Failed to load model: " + model_path);
    }
}

InferEngine::~InferEngine() = default;

bool InferEngine::loadModel(const std::string& model_path) 
{
    if (!std::filesystem::exists(model_path)) //check if model file ecxists
    {
        return false;
    }

    try 
    {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        //creating session
#ifdef _WIN32 //if win32 preprocessor macro is defined then do this
        std::wstring wmodel_path(model_path.begin(), model_path.end()); //idk saw this on google but idt wits necessary
        session_ = std::make_unique<Ort::Session>(env_, wmodel_path.c_str(), options);
#else
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), options); //from what i understand this is what actually makes the session
#endif

        return true;
    } 
    catch (const Ort::Exception& e) 
    {
        return false;
    } 
    catch (...) 
    {
        return false; //catch all exceptions
    }
}

cv::Mat InferEngine::infer(const cv::Mat& input_blob) 
{
    if (input_blob.empty()) 
    {
        return cv::Mat(); //empty input check
    }

    if (!session_) 
    {
        return cv::Mat(); //session initialization check
    }

    try {
        //getting blob dims, this shld be a 4d tensor
        std::vector<int64_t> shape_of_input_tensor;
        if (input_blob.dims == 4) 
        {
            for (int i = 0; i < 4; i++) 
            {
                shape_of_input_tensor.push_back(input_blob.size[i]);
            }
        } 
        else if (input_blob.dims == 2) 
        {
            //flattened input test case could either be n,total or total,1
            int total_elements;
            if (input_blob.rows == 1) 
            {
                total_elements = input_blob.cols;
            } 
            else 
            {
                total_elements = input_blob.rows;
            }

            
            //yolov8 -- 3 channels each 640x640 and total elements is like 3 * 640 * 640 = 1,228,800
            // so we can assume the input is 1,3,h,w where h=w
            int size_spatial = total_elements / 3;
            int h = static_cast<int>(std::sqrt(size_spatial));
            int w = h;
            shape_of_input_tensor = {1, 3, h, w};
        } 
        else 
        {
            return cv::Mat();
        }

        //total num elements
        size_t input_tensor_size = 1;
        for (size_t i = 0; i < shape_of_input_tensor.size(); i++) 
        {
            input_tensor_size *= shape_of_input_tensor[i];
        }

        //get ptr to input data
        float* input_ptr = nullptr;
        if (input_blob.isContinuous()) 
        {
            input_ptr = (float*)input_blob.data;
        } 
        else 
        {
            return cv::Mat(); //ye error handling wagheira
        }

        //input tensor
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(mem_info, input_ptr, input_tensor_size,shape_of_input_tensor.data(), shape_of_input_tensor.size());

        //getting input and output names (dynmaically)
        Ort::AllocatorWithDefaultOptions allocater;
        Ort::AllocatedStringPtr dynamic_input_name_ptr = session_->GetInputNameAllocated(0, allocater);
        Ort::AllocatedStringPtr dynamic_output_name_ptr = session_->GetOutputNameAllocated(0, allocater);
        
        const char* inputs_list[] = {dynamic_input_name_ptr.get()};
        const char* outputs_list[] = {dynamic_output_name_ptr.get()};

        //running inference
        std::vector<Ort::Value> output_tensors = session_->Run(Ort::RunOptions{nullptr},inputs_list, &input_tensor, 1,outputs_list, 1);

        //getting output tensor
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        std::vector<int64_t> output_tensor_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

        //making cv::mat from out output above, returned as 2d matrix
        if (output_tensor_shape.size() >= 2) 
        {
            int row_count = static_cast<int>(output_tensor_shape[output_tensor_shape.size() - 2]);
            int cols_count = static_cast<int>(output_tensor_shape[output_tensor_shape.size() - 1]);
            
            //              copy data
            cv::Mat output(row_count, cols_count, CV_32F);
            std::memcpy(output.data, output_data, row_count * cols_count * sizeof(float));
            
            return output;
        }

        return cv::Mat();
    } 
    catch (const Ort::Exception& e) 
    {
        return cv::Mat();
    } 
    catch (...) 
    {
        return cv::Mat(); //error handling somehow fixes the code idk
    }
}