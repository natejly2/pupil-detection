#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
using namespace cv;
void image_remap(Mat& Input, Mat& Output, Mat& PX, Mat& PY, uchar VAL);
cv::RotatedRect recalculate_ellipse(
    const cv::RotatedRect& ellipse,
    const cv::Mat& PX,
    const cv::Mat& PY
);
void read_camera_polynomials(Mat& PX, Mat& PY, int vers);
