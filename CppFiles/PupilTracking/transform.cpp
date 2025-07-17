#include "transform.h"
#include <opencv2/opencv.hpp>

using namespace cv;
using namespace std;

void image_remap(Mat& Input, Mat& Output, Mat& PX, Mat& PY, uchar VAL)
//
// Transform Input image into Output using found 2d polynomials PX and PY
//
{
    
    Mat_<float> map_x(Input.size()), map_y(Input.size());
    

    float aaa[15];
    float bbb[15];

    for (int k = 0; k < PX.rows; k++)
    {
        aaa[k] = PX.at<double>(k, 0);
        bbb[k] = PY.at<double>(k, 0);
    }

    // Generate x and y 2D maps using polynomial coefficients

    for (int i = 0; i < map_x.rows; i++)
    {
        float y = i;
        for (int j = 0; j < map_x.cols; j++)
        {
            float x = j;
            float value_x;
            float value_y;
            value_x = aaa[0] + aaa[1] * x + aaa[2] * y;
            value_y = bbb[0] + bbb[1] * x + bbb[2] * y;
            if (PX.rows > 3)
            {
                value_x = value_x + aaa[3] * x * y + aaa[4] * x * x + aaa[5] * y * y;
                value_y = value_y + bbb[3] * x * y + bbb[4] * x * x + bbb[5] * y * y;
            }
            if (PX.rows > 6)
            {
                value_x = value_x + aaa[6] * x * x * y + aaa[7] * x * y * y + aaa[8] * x * x * x + aaa[9] * y * y * y;
                value_y = value_y + bbb[6] * x * x * y + bbb[7] * x * y * y + bbb[8] * x * x * x + bbb[9] * y * y * y;
            }
            if (PX.rows > 10)
            {
                value_x = value_x + (aaa[10] * x * x * x * y + aaa[11] * x * x * y * y + aaa[12] * x * y * y * y + aaa[13] * x * x * x * x + aaa[14] * y * y * y * y);
                value_y = value_y + (bbb[10] * x * x * x * y + bbb[11] * x * x * y * y + bbb[12] * x * y * y * y + bbb[13] * x * x * x * x + bbb[14] * y * y * y * y);
            }


            map_x.at<float>(i, j) = value_x;
            map_y.at<float>(i, j) = value_y;


        }


    }

    // Convert map to integer
   // Mat map_xi;
   // Mat map_yi;
   // convertMaps(map_x, map_y, map_xi, map_yi,CV_16SC2,false);
    //volchok


    remap(Input, Output, map_x, map_y, INTER_CUBIC, BORDER_CONSTANT, Scalar(VAL, VAL, VAL));
   

 
    // remove edge pixels


}

cv::RotatedRect recalculate_ellipse(
    const cv::RotatedRect& ellipse,
    const cv::Mat& PX,
    const cv::Mat& PY
)
{
    // take initial ellipse parameters xc,yc,rx,ry,eangle
    //  apply zoom transform given by PX, PY and return new ellipse parameters
    // rxc,ryc,rex,rey,reangle

    // unpack the incoming RotatedRect
    float xc = ellipse.center.x;
    float yc = ellipse.center.y;
    float rx = ellipse.size.width * 0.5f;
    float ry = ellipse.size.height * 0.5f;
    float eangle = ellipse.angle;

    int NE = 120;

    float  theta = eangle * CV_PI / 180.f;          // radians
    float  cosT = std::cos(theta);
    float  sinT = std::sin(theta);

    std::vector<cv::Point2f> srcPts;
    srcPts.reserve(NE);

    for (int k = 0; k < NE; ++k)
    {
        float t = 2.0f * CV_PI * k / NE;          // parametric angle
        float ct = std::cos(t);
        float st = std::sin(t);

        // rotated point
        float x = xc + rx * ct * cosT - ry * st * sinT;
        float y = yc + rx * ct * sinT + ry * st * cosT;

        srcPts.emplace_back(x, y);
    }

    constexpr int   MAX_ITERS = 6;      // Newton iterations
    constexpr float EPS = 1e-3f;       // step for finite-difference Jacobian
    constexpr float TOL = 1e-4f;       // convergence threshold

    const int order = PX.rows;         // 3 → up to x,y | 6 → up to x²,y² | …

    /* --------------------------------------------------------------------- */
    /* 1. copy polynomial coefficients into flat float[15] arrays            */
    /* --------------------------------------------------------------------- */
    float a[15] = { 0 }, b[15] = { 0 };
    for (int k = 0; k < order; ++k)
    {
        a[k] = static_cast<float>(PX.at<double>(k, 0));
        b[k] = static_cast<float>(PY.at<double>(k, 0));
    }

    /* --------------------------------------------------------------------- */
    /* 2. helper lambdas: evaluate poly & (numerical) partial derivatives    */
    /* --------------------------------------------------------------------- */
    auto evalPoly = [order](float x, float y, const float* c) -> float
        {
            float v = c[0] + c[1] * x + c[2] * y;
            if (order > 3)
                v += c[3] * x * y + c[4] * x * x + c[5] * y * y;
            if (order > 6)
                v += c[6] * x * x * y + c[7] * x * y * y
                + c[8] * x * x * x + c[9] * y * y * y;
            if (order > 10)
                v += c[10] * x * x * x * y + c[11] * x * x * y * y
                + c[12] * x * y * y * y + c[13] * x * x * x * x
                + c[14] * y * y * y * y;
            return v;
        };

    auto deriv = [&](float x, float y,
        const float* c,
        float& dfdx, float& dfdy)
        {
            // simple central differences: df/dx, df/dy
            dfdx = (evalPoly(x + EPS, y, c) - evalPoly(x - EPS, y, c)) / (2 * EPS);
            dfdy = (evalPoly(x, y + EPS, c) - evalPoly(x, y - EPS, c)) / (2 * EPS);
        };

    /* --------------------------------------------------------------------- */
    /* 3. Newton inversion loop for each contour point                       */
    /* --------------------------------------------------------------------- */
    std::vector<cv::Point2f> dstPts(srcPts.size());

    for (size_t i = 0; i < srcPts.size(); ++i)
    {
        // (xd,yd) = distorted – the point we *have*
        const float xd = srcPts[i].x;
        const float yd = srcPts[i].y;

        // start guess: assume distortion is small → xd,yd already close
        float xu = xd;
        float yu = yd;

        for (int it = 0; it < MAX_ITERS; ++it)
        {
            // forward map at current guess
            const float Fx = evalPoly(xu, yu, a) - xd;
            const float Fy = evalPoly(xu, yu, b) - yd;

            if (std::fabs(Fx) + std::fabs(Fy) < TOL) break;   // converged

            float dFxdx, dFxdy, dFydx, dFydy;
            deriv(xu, yu, a, dFxdx, dFxdy);
            deriv(xu, yu, b, dFydx, dFydy);

            const float det = dFxdx * dFydy - dFxdy * dFydx;
            if (std::fabs(det) < 1e-12f) break;               // singular

            // Newton step: [xu,yu] ← [xu,yu] − J⁻¹·F
            xu -= (dFydy * Fx - dFxdy * Fy) / det;
            yu -= (-dFydx * Fx + dFxdx * Fy) / det;
        }

        dstPts[i].x = xu;            // now UNDISTORTED
        dstPts[i].y = yu;
    }

    // pack up the new ellipse
    cv::RotatedRect e2 = cv::fitEllipse(dstPts);   // needs ≥5 pts

    float rxc = e2.center.x;
    float ryc = e2.center.y;
    float rex = e2.size.width * 0.5f;
    float rey = e2.size.height * 0.5f;
    float reangle = e2.angle;

    return cv::RotatedRect(
        cv::Point2f(rxc, ryc),
        cv::Size2f(rex * 2.0f, rey * 2.0f),
        reangle
    );
}

void read_camera_polynomials(Mat& PX, Mat& PY, int vers)
{

    float aaa[15];
    float bbb[15];
    if (vers == 0)
    {
        // OLD COEFFICIENTS FOR STEREO CAMERA
        aaa[0] = 49.3327484;
        aaa[1] = 0.313052624;
        aaa[2] = -0.268833011;
        aaa[3] = 0.000697896117;
        aaa[4] = 0.00263804453;
        aaa[5] = 0.000402396632;
        aaa[6] = 1.22087647e-06;
        aaa[7] = -1.78134894e-06;
        aaa[8] = -3.34541824e-06;
        aaa[9] = 6.22241657e-07;
        aaa[10] = -1.66110670e-09;
        aaa[11] = 7.09257042e-10;
        aaa[12] = -1.05600118e-09;
        aaa[13] = 8.04536882e-10;
        aaa[14] = -5.05777031e-10;

        bbb[0] = 39.9674644;
        bbb[1] = -0.286878079;
        bbb[2] = 0.617642760;
        bbb[3] = 0.00128830154;
        bbb[4] = 0.000474616652;
        bbb[5] = 0.00141545793;
        bbb[6] = -2.15545447e-06;
        bbb[7] = 8.81056678e-07;
        bbb[8] = -2.72812137e-08;
        bbb[9] = -2.85000988e-06;
        bbb[10] = 3.01577985e-10;
        bbb[11] = -1.67554082e-09;
        bbb[12] = 2.81702495e-10;
        bbb[13] = -3.02898331e-11;
        bbb[14] = 1.49710000e-09;
    }
    // NEW COEFFICIENTS FOR STEREO CAMERA CORRECTION
    else
    {
        aaa[0] = 51.8531113;
        aaa[1] = 0.431856513;
        aaa[2] = -0.234688565;
        aaa[3] = 0.000727739593;
        aaa[4] = 0.00177165726;
        aaa[5] = 0.000481563708;
        aaa[6] = 1.75251316e-07;
        aaa[7] = -2.32387106e-06;
        aaa[8] = -1.54169163e-06;
        aaa[9] = 1.10212386e-06;
        aaa[10] = -1.15611208e-10;
        aaa[11] = -2.96004554e-10;
        aaa[12] = 7.99325939e-10;
        aaa[13] = -2.61034749e-10;
        aaa[14] = -1.95401628e-09;

        bbb[0] = 12.6356163;
        bbb[1] = -0.223098874;
        bbb[2] = 0.825352252;
        bbb[3] = 0.00122782716;
        bbb[4] = 0.000314956123;
        bbb[5] = 0.000432871137;
        bbb[6] = -1.72658724e-06;
        bbb[7] = 3.80899365e-07;
        bbb[8] = 4.06708907e-08;
        bbb[9] = 6.59616603e-07;
        bbb[10] = -2.61479643e-10;
        bbb[11] = -4.32392039e-11;
        bbb[12] = -7.11899650e-10;
        bbb[13] = -3.07357980e-12;
        bbb[14] = -3.71893405e-09;
    }







    for (int k = 0; k < 15; k++)
    {
        PX.at<double>(k, 0) = aaa[k];
        PY.at<double>(k, 0) = bbb[k];
    }
    int kkk = 0;
}