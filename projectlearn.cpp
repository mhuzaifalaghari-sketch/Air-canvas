#include <QApplication>
#include <QMainWindow>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QPushButton>
#include <QLabel>
#include <QWidget>
#include <Qtimer>
#include <QPixmap>
#include <QProgressBar>
#include <QStackedWidget>
#include <QLineEdit>
#include <fstream>
#include <string>
#include <sstream>
#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;
using namespace cv;

class IDisplay {
public:
    virtual void display(Mat frame, QLabel* label) = 0; 
};


class FrameDisplay : public IDisplay {
public:
    void display(Mat frame, QLabel* label) override { 
        cvtColor(frame, frame, COLOR_BGR2RGB);
        QImage qimg(frame.data, frame.cols, frame.rows, frame.step, QImage::Format_RGB888);
        label->setPixmap(QPixmap::fromImage(qimg));
    }
};

// Conver Mat to QImage and display in QLabel
void displayFrame(Mat frame, QLabel* label)
{
    // Convert BGR (OpenCV) to RGB (Qt)
    cv::cvtColor(frame, frame, COLOR_BGR2RGB);

    // Create QImage from Mat
    QImage qimg(frame.data, frame.cols, frame.rows, frame.step, QImage::Format_RGB888);

    // Display in label
    label->setPixmap(QPixmap::fromImage(qimg));
}


class ColorData {
private:
    vector<vector<int>> mycolours;      
    vector<Scalar> mycolourvalues;      

public:
  
    ColorData() {
        mycolours = { {161,102,0,255,255,255},    // orange colour
                      {179,255,255,161,71,130},    // green
                      {0,59,220,255,255,255} };   // yellow

        mycolourvalues = { {51,153,255}, {0,255,0}, {60,100,100} };
    }

    vector<vector<int>> getMyColours() const { return mycolours; }
    vector<Scalar> getMyColourValues() const { return mycolourvalues; }
};

class ColorDetectorBase {
protected:
    vector<vector<Point>> countours;  
    Point po;

public:
    virtual Point get_countour(Mat dilatedimg) = 0; 
};


class ColorDetector : public ColorDetectorBase {
private:
    Mat& img;  

public:
 
    ColorDetector(Mat& externalImg) : img(externalImg) {
        po = Point(0, 0);
    }


    Point get_countour(Mat dilatedimg) override {
        findContours(dilatedimg, countours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        vector<Rect> boundrect(countours.size());
        vector<vector<Point>> conPoly(countours.size());

        for (int i = 0; i < countours.size(); i++) {
            int area = contourArea(countours[i]);
            if (area > 50) {
                float peri = arcLength(countours[i], true);
                approxPolyDP(countours[i], conPoly[i], 0.02 * peri, true);
                boundrect[i] = boundingRect(conPoly[i]);
                po.x = boundrect[i].x + boundrect[i].width / 2;
                po.y = boundrect[i].y + boundrect[i].width / 2;
            }

            drawContours(img, countours, -1, (256, 0, 256), 2);
            rectangle(img, boundrect[i].tl(), boundrect[i].br(), Scalar(0, 255, 0));
        }
        return po;
    }
};

vector<vector<int>> mycolours{ {179,255,255,53,106,138}, // orange colour      this is a nested vector it store values of colour just like a 2d array these values are the tested values that are detected
                    {64,99,182,255,255,255},//green
                       {0,59,220,255,255,255} };//yellow

vector<Scalar> mycolourvalues{ {51,153,255},{0,255,0},{60,100,100} }; // these are the colours to show when colour of object is detected 
//now we want contour of the pen so that we draw a circle on that point
vector<vector<Point>>countours;// this is also an nested vactor and store the countor points (edge points)

Point po(0, 0);// initializing point po with x = 0 and y = 0
vector<vector<int>> points; // this is as {{x,y,0},{x,y,1}} 0 mean green so draw green circle // nested vector store the points 


Mat img;
Point get_countour(Mat dilatedimg) {

    findContours(dilatedimg, countours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);//find countor finds the contour points and saves them in countor vecter

    vector<Rect> boundrect(countours.size());// return the size countours which actually how many contours are found; 

    vector<vector<Point>> conPoly(countours.size()); // nesated vector 
    //now that we have countour we just want point to be detected so that we can print a circle there
    for (int i = 0; i < countours.size();i++) {
        int area = contourArea(countours[i]);//gives the area of countour of object at i position 
        if (area > 50) { // this is so that it doesnt take any background point 

            float peri = arcLength(countours[i], true); // this returns the arc lenght of countours ati i position 
            approxPolyDP(countours[i], conPoly[i], 0.02 * peri, true);
            boundrect[i] = boundingRect(conPoly[i]);
            po.x = boundrect[i].x + boundrect[i].width / 2;
            po.y = boundrect[i].y + boundrect[i].width / 2;

        }

        drawContours(img, countours, -1, (256, 0, 256), 2);
        rectangle(img, boundrect[i].tl(), boundrect[i].br(), Scalar(0, 255, 0));
        // imshow("img", img);
    }
    return po;
}


class DrawEngine {
private:
    vector<vector<int>>& pointsRef;  
    vector<Scalar>& colorValuesRef;  // Reference

public:
    // Constructor with references
    DrawEngine(vector<vector<int>>& pts, vector<Scalar>& colors)
        : pointsRef(pts), colorValuesRef(colors) {
    }

    void draw(Mat& img) {
        for (int i = 0; i < pointsRef.size(); i++) {
            circle(img, Point(pointsRef[i][0], pointsRef[i][1]), 10,
                colorValuesRef[pointsRef[i][2]], FILLED);
        }
    }
};

class DetectionProcessor {
private:
    ColorDetector* detector;  
    DrawEngine* drawer;

public:
    DetectionProcessor(Mat& img, vector<vector<int>>& points, vector<Scalar>& colorValues)
        : detector(new ColorDetector(img)),
        drawer(new DrawEngine(points, colorValues)) {
    }

    vector<vector<int>> detectColour(Mat img, vector<vector<int>> mycolours) {
        Mat hsv_image;
        cvtColor(img, hsv_image, COLOR_BGR2HSV);

        for (int i = 0; i < mycolours.size(); i++) {
            Scalar lower(mycolours[i][0], mycolours[i][1], mycolours[i][2]);
            Scalar upper(mycolours[i][3], mycolours[i][4], mycolours[i][5]);
            Mat mask;
            inRange(hsv_image, lower, upper, mask);

            Point p = detector->get_countour(mask);
            points.push_back({ p.x, p.y, i });
        }
        return points;
    }

    void performDraw(Mat& img) {
        drawer->draw(img);
    }

    ~DetectionProcessor() {
        delete detector;
        delete drawer;
    }
};

vector<vector<int>> detect_colour(Mat img) {  // THE RETURN TYPE IS A VECTOR AS WE ARE RETURNIG A VECTOR POINTS

    Mat hsv_image;

    cvtColor(img, hsv_image, COLOR_BGR2HSV);
    for (int i = 0; i < mycolours.size(); i++)
    {
        Scalar lower(mycolours[i][0], mycolours[i][1], mycolours[i][2]);
        Scalar upper(mycolours[i][3], mycolours[i][4], mycolours[i][5]);
        Mat mask;
        inRange(hsv_image, lower, upper, mask);
        // imshow(to_string(i), mask);
        //as the colour is detected find countour around that color
        Point p = get_countour(mask); // return the mid point of rectangle drwan arround the object

        points.push_back({ p.x, p.y, i }); // i represents the colour as we have store three colours in mycolour vector

    }

    return points;


}

void draw(vector<vector<int>> points, vector<Scalar> mycolourvalues) {
    for (int i = 0; i < points.size(); i++) {

        circle(img, Point(points[i][0], points[i][1]), 10, mycolourvalues[points[i][2]], FILLED);
    }

}
int main(int argc, char* argv[])
{

    QApplication app(argc, argv);// when we click on mouse or on keybord this distributes the clicks resposes to correct widget 
    //Qapplication is also resposibile to start the application and run until we close it 
    app.setApplicationName("AIR INK");    // For task manager and sets title 
    app.setWindowIcon(QIcon("WIndowIcon.png"));//  QIcon loads image and setWindowicon sets the picture 
    QStackedWidget* stackpages = new QStackedWidget();//it is like a list at the backend which store the widgets when we do ->addWidget() and when we do setcurrenetindex(0) it shows the widget at index 0
    // Create main window
    QMainWindow window;
    window.showMaximized();// runs full screen when runned 
    QWidget* centeredwidget = new QWidget(&window); //creating a widget in window

    window.setCentralWidget(stackpages); //set central wdget is resposibile to show the wigets in our case without setCentral wiget can be  showin with ->show() or by anu other function it also brings the widget at center and as we are using QStack so we want our required page to be show which are store in Qstack so we want to show qstack othere widgets are not showen 
    QVBoxLayout* Layout = new QVBoxLayout(centeredwidget);//creates a vertical bax layout which makes the content in video ajdustable when resizing it    
    Layout->setContentsMargins(0, 0, 0, 0);
    Layout->setSpacing(0);
    QLabel* label = new QLabel();// creates a label widget 

    label->setPixmap(QPixmap("loading.png"));
    label->setScaledContents(true);
    Layout->addWidget(label);//adding label to vertical layout so that it is adjustable 

    // CHANGED: Spinner replaced with Loading Bar

    // writing code for page 2 before loading bar so that we can switch pages as the loading bar ends 
    // as sequnces of coding for pages doesnt matter as they are in Qstack which only shows the page we want 
    QWidget* page2 = new QWidget(&window);
    page2->setStyleSheet("background-color: #000000");
    QVBoxLayout* mainlayout = new QVBoxLayout(page2);
    mainlayout->setContentsMargins(50, 50, 50, 50);
    mainlayout->setSpacing(20);

    //title   
    QLabel* TitilePage2 = new QLabel("LOGIN TO USE\n  AIR INK");
    TitilePage2->setAlignment(Qt::AlignHCenter);
    TitilePage2->setStyleSheet(
        "QLabel {"
        "    font-size: 54px;"
        "    font-weight: bold;"
        "    background: transparent;"
        "    color: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
        "        stop:0 #ffffff,"
        "        stop:1 #484848);"
        "    letter-spacing: 4px;"
        "    text-transform: uppercase;"
        "}"
    );
    // signupbutton
    QPushButton* signup = new QPushButton("Sign up");
    signup->setStyleSheet(
        "QPushButton {"
        "    background-color: transparent;"
        "    color: #ffffff;"
        "    border: 2px solid #444444;"
        "    border-radius: 10px;"
        "    padding: 14px;"
        "    font-size: 16px;"
        "    font-weight: bold;"
        "    letter-spacing: 3px;"
        "    margin-top: 30px;"
        "}"
        "QPushButton:hover {"
        "    border: 2px solid #9900ff;"      // ← Only border changes on hover
        "    color: #9900ff;"
        "}"
        "QPushButton:pressed {"
        "    border: 2px solid #ff00d9;"
        "    color: #ff00d9;"
        "}");

    // password field

    QLineEdit* inputPasswordfield = new QLineEdit();
    inputPasswordfield->setEchoMode(QLineEdit::Password); // makes password invisible while writing 
    inputPasswordfield->setPlaceholderText("ENTER YOUR PASSWORD");
    inputPasswordfield->setStyleSheet("QLineEdit {"
        "    background-color: #1a1a1a;"
        "    border: 2px solid #333333;"
        "    border-radius: 8px;"
        "    padding: 12px;"
        "    font-size: 14px;"
        "    color: white;"
        "}"
        "QLineEdit:focus {"
        "    border: 2px solid #9900ff;"
        "}");
    // username inputfield
    QLineEdit* inputUsernamefied = new QLineEdit();
    inputUsernamefied->setStyleSheet(
        "    background-color: #1a1a1a;"
        "    border: 2px solid #333333;"
        "    border-radius: 8px;"
        "    padding: 12px;"
        "    font-size: 14px;"
        "    color: white;"
        "}"
        "QLineEdit:focus {"
        "    border: 2px solid #9900ff;"
        "}"
    );
    inputUsernamefied->setPlaceholderText("ENTER YOUR USERNAME");
    QPushButton* signin = new QPushButton("SIGN IN");
    signin->setStyleSheet("QPushButton {"
        "    background-color: transparent;"
        "    color: #ffffff;"
        "    border: 2px solid #444444;"
        "    border-radius: 10px;"
        "    padding: 14px;"
        "    font-size: 16px;"
        "    font-weight: bold;"
        "    letter-spacing: 3px;"
        "    margin-top: 30px;"
        "}"
        "QPushButton:hover {"
        "    border: 2px solid #9900ff;"
        "    color: #9900ff;"
        "}"
        "QPushButton:pressed {"
        "    border: 2px solid #ff00d9;"
        "    color: #ff00d9;"
        "}");
    // matching input from file and user 

    QObject::connect(signin, &QPushButton::clicked, [=]() {
        // for username data from file and app
        bool match = false;
        QString appUsername = inputUsernamefied->text();
        string stdappUsername = appUsername.toStdString();
        cout << "stdapp" << stdappUsername << endl;
        string fUsername;
        QLabel* errormess = new QLabel("INCORRECT USENRMAE OR PASSWORD");
        QString appPassword = inputPasswordfield->text();
        string stdappapppassword = appPassword.toStdString();
        cout << "stdapp" << stdappapppassword << endl;
        string fPassword;
        string file_line;
        ifstream file;

        file.open("C:/Users/Huzaifa Laghari/Desktop/projectsemester2/email.txt", ios::in);
        while (getline(file, file_line)) {
            stringstream ss(file_line);

            getline(ss, fPassword, ',');
            getline(ss, fUsername, ',');
            if (fPassword[0] == ' ')fPassword.erase(0, 1);
            if (fUsername[0] == ' ')fUsername.erase(0, 1);
            if (fPassword == stdappapppassword && fUsername == stdappUsername) {
                match = true;
            }
            else {
                errormess->setStyleSheet(
                    "QLabel {"
                    "    color: #ff4444;"
                    "    font-size: 12px;"
                    "    font-weight: bold;"
                    "    letter-spacing: 0.5px;"
                    "    padding: 8px;"
                    "    background-color: rgba(255, 68, 68, 0.1);"
                    "    border: 1px solid #ff4444;"
                    "    border-radius: 5px;"
                    "    margin-top: 5px;"
                    "}"

                );

            }

      
        }
        if (!match) {
            mainlayout->addWidget(errormess);
        }
        else if (match) {

            QWidget* canvaspage = new QWidget();
            stackpages->addWidget(canvaspage);
            canvaspage->setStyleSheet("background-color: #000000");
            QVBoxLayout* canvaspagecontainer = new QVBoxLayout(canvaspage);
            QLabel* Titlecanvaspage = new QLabel("Welcome TO AIR INK");
            Titlecanvaspage->setStyleSheet("QLabel {"
                "    font-size: 54px;"
                "    font-weight: bold;"
                "    background: transparent;"
                "    color: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
                "        stop:0 #ffffff,"
                "        stop:1 #484848);"
                "    letter-spacing: 4px;"
                "    text-transform: uppercase;"
                "}");
            canvaspagecontainer->addWidget(Titlecanvaspage);
            Titlecanvaspage->setAlignment(Qt::AlignCenter);
            stackpages->setCurrentIndex(3);
            QLabel* frameo = new QLabel;
            canvaspagecontainer->addWidget(frameo);
            frameo->setAlignment(Qt::AlignCenter);
            Mat dilated_img, grey_img, hsv_image;
            VideoCapture web(0);


            ColorData colorData;  
            FrameDisplay frameDisplay;  

            while (true) {

                web.read(img);

                DetectionProcessor processor(img, points, mycolourvalues);
                points = processor.detectColour(img, colorData.getMyColours());
                processor.performDraw(img);
                waitKey(1);
                frameDisplay.display(img, frameo);
            }



        }


        });






    // SIGN UP BUTTON
    QWidget* signuppage = new QWidget(&window);
    signuppage->setStyleSheet("background-color: #000000");
    QLabel* Signuptitle = new QLabel("SIGN UP");
    Signuptitle->setAlignment(Qt::AlignHCenter);
    Signuptitle->setStyleSheet("QLabel {"
        "    font-size: 54px;"
        "    font-weight: bold;"
        "    background: transparent;"
        "    color: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
        "        stop:0 #ffffff,"
        "        stop:1 #484848);"
        "    letter-spacing: 4px;"
        "    text-transform: uppercase;"
        "}");


    QVBoxLayout* signupcont = new QVBoxLayout(signuppage);
    signupcont->setContentsMargins(50, 50, 50, 50);

    signupcont->addWidget(Signuptitle);
    QLineEdit* Email = new QLineEdit();
    Email->setPlaceholderText("ENTER YOUR EMAIL");
    Email->setStyleSheet("    background-color: #1a1a1a;"
        "    border: 2px solid #333333;"
        "    border-radius: 8px;"
        "    padding: 12px;"
        "    font-size: 14px;"
        "    color: white;"
        "}"
        "QLineEdit:focus {"
        "    border: 2px solid #9900ff;"
        "}");

    signupcont->addWidget(Email);
    QLineEdit* Username = new QLineEdit();
    Username->setPlaceholderText("ENTER YOUR USERNAME");
    Username->setStyleSheet("    background-color: #1a1a1a;"
        "    border: 2px solid #333333;"
        "    border-radius: 8px;"
        "    padding: 12px;"
        "    font-size: 14px;"
        "    color: white;"
        "}"
        "QLineEdit:focus {"
        "    border: 2px solid #9900ff;"
        "}");

    signupcont->addWidget(Username);

    QLineEdit* password = new QLineEdit();
    password->setStyleSheet("    background-color: #1a1a1a;"
        "    border: 2px solid #333333;"
        "    border-radius: 8px;"
        "    padding: 12px;"
        "    font-size: 14px;"
        "    color: white;"
        "}"
        "QLineEdit:focus {"
        "    border: 2px solid #9900ff;"
        "}");
    password->setEchoMode(QLineEdit::Password);
    password->setPlaceholderText("ENTER YOUR PASSWORD");

    //adding password to Vertical box layout
    signupcont->addWidget(password);

    QLineEdit* ConfirmPasswo = new QLineEdit();
    ConfirmPasswo->setStyleSheet("    background-color: #1a1a1a;"
        "    border: 2px solid #333333;"
        "    border-radius: 8px;"
        "    padding: 12px;"
        "    font-size: 14px;"
        "    color: white;"
        "}"
        "QLineEdit:focus {"
        "    border: 2px solid #9900ff;"
        "}");
    ConfirmPasswo->setEchoMode(QLineEdit::Password);
    signupcont->addWidget(ConfirmPasswo);
    ConfirmPasswo->setPlaceholderText("CONFIRM YOUR PASSWORD");

    // signup button to compile Every thing 
    QPushButton* SignupF = new QPushButton("SIGN UP");
    SignupF->setStyleSheet("QPushButton {"
        "    background-color: transparent;"
        "    color: #ffffff;"
        "    border: 2px solid #444444;"
        "    border-radius: 10px;"
        "    padding: 14px;"
        "    font-size: 16px;"
        "    font-weight: bold;"
        "    letter-spacing: 3px;"
        "    margin-top: 30px;"
        "}"
        "QPushButton:hover {"
        "    border: 2px solid #9900ff;"
        "    color: #9900ff;"
        "}"
        "QPushButton:pressed {"
        "    border: 2px solid #ff00d9;"
        "    color: #ff00d9;"
        "}");
    signupcont->addWidget(SignupF);
    //\projectsemester2.exe
   // TitilePage2->setAlignment(Qt::AlignCenter);
    mainlayout->addWidget(TitilePage2);
    mainlayout->addWidget(inputPasswordfield);
    mainlayout->addWidget(inputUsernamefied);
    mainlayout->addWidget(signin);
    mainlayout->addWidget(signup);


    //converting QT's string to normal std (c++) string beacause we cannot use QT's string with fstream file 
    QObject::connect(SignupF, &QPushButton::clicked, [=]() {// connecting with signup button so that it fecthes as the signup button is pressed
        // This runs when user clicks button
        QString passwordapp = password->text();
        string stdpassword = passwordapp.toStdString();

        QString confirmpasswordapp = ConfirmPasswo->text();
        string  stdconfirmpass = confirmpasswordapp.toStdString();

        QString Usernameapp = Username->text();
        string stdUsername = Usernameapp.toStdString();

        QString Emailapp = Email->text();
        string stdEmail = Emailapp.toStdString();
        bool MatchSignup = false;


        fstream file;
        file.open("C:/Users/Huzaifa Laghari/Desktop/projectsemester2/email.txt", ios::app);
        if (!file.is_open()) { cout << "FILE DIDNT OPEN : \n\n\n"; }
        if (stdconfirmpass == stdpassword) {
            file << stdpassword << "," << stdUsername << "," << stdEmail << endl;//file content as stdpassword : std email : stdUsername
            MatchSignup = true;
        }
        else {
            QLabel* notmatcherror = new QLabel("Incorrect password try again");
            notmatcherror->setStyleSheet(
                "QLabel {"
                "    color: #ff4444;"
                "    font-size: 12px;"
                "    font-weight: bold;"
                "    letter-spacing: 0.5px;"
                "    padding: 8px;"
                "    background-color: rgba(255, 68, 68, 0.1);"
                "    border: 1px solid #ff4444;"
                "    border-radius: 5px;"
                "    margin-top: 5px;"
                "}"

            );

            signupcont->addWidget(notmatcherror);
            if (stdconfirmpass == stdpassword) {
                MatchSignup = true;
                delete notmatcherror;
            }
        }
        file.close();

        if (MatchSignup) {
            stackpages->setCurrentIndex(1);
            QLabel* backaftersignup = new QLabel("SIGN UP SUCCESFUL\nSIGN IN AGAIN");
            backaftersignup->setStyleSheet(
                "QLabel {"
                "    color: #fcfcfc;"
                "    font-size: 12px;"
                "    font-weight: bold;"
                "    letter-spacing: 0.5px;"
                "    padding: 8px;"
                "    background-color: rgba(255, 68, 68, 0.1);"
                "    border: 1px solid #ffffff;"
                "    border-radius: 5px;"
                "    margin-top: 5px;"
                "}"

            );
            mainlayout->addWidget(backaftersignup);
        }

        });
    stackpages->addWidget(centeredwidget);
    stackpages->addWidget(page2);
    stackpages->addWidget(signuppage);



    QObject::connect(signup, &QPushButton::clicked, [stackpages]() {
        stackpages->setCurrentIndex(2);// connecting signup button to display nsignup button 
        });
    //AIR INK



    QProgressBar* loadingBar = new QProgressBar(label);
    loadingBar->setRange(0, 100);  // Normal mode (0% to 100%)
    loadingBar->setValue(0);       // Start at 0%
    loadingBar->setTextVisible(true);
    loadingBar->setFixedWidth(400);   // Wider for loading bar
    loadingBar->setFixedHeight(10);   // Thin bar height

    loadingBar->setStyleSheet(
        "QProgressBar {"
        "    background-color: rgba(0, 0, 0, 100);"
        "    border-radius: 5px;"
        "}"
        "QProgressBar::chunk {"
        "    background-color: #ffffff;"
        "    border-radius: 5px;"
        "}"
    );

    // Position at bottom center
    auto positionLoadingBar = [&]() {
        int x = (label->width()) - 25;  // Center horizontally
        int y = label->height() + 50;        // 100px from bottom
        loadingBar->move(x, y);
        };

    // Position initially
    positionLoadingBar();

    // Show loading bar
    loadingBar->show();

    // Animate loading bar progress
    QTimer* progressTimer = new QTimer();
    int progress = 0;

    QObject::connect(progressTimer, &QTimer::timeout, [&]() {
        progress += 2;
        loadingBar->setValue(progress);

        if (progress >= 100) {
            progressTimer->stop();
            loadingBar->hide();
            stackpages->setCurrentIndex(1);
        }

        });

    progressTimer->start(50);  // Update every 50ms (100% in 2.5 seconds)


    return app.exec();// runs untill you close the program
}