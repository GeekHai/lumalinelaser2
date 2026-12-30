#pragma once
#include <LumaSensor.hpp>
#include <QFutureWatcher>
#include <QTimer>
#include <QWidget>
#include <QElapsedTimer>
#include <QThreadPool>
#include <functional>
#include <memory>

namespace Ui { class Window; }

namespace luma {
class CalibrationDialog;
class HandEyeDialog;
class MotorDialog;
class Window final : public QWidget {
public:
    Window(Client client, QString endpoint);
    ~Window() override;
private:
    using Command = std::function<void(const Client &)>;
    struct Result {
        Preview preview;
        std::vector<CenterlineAlgorithmInfo> algorithms;
        bool hasAlgorithms = false;
        QString error;
    };
    void request(Command command = {});
    void display(Preview data);
    void edit(bool camera);
    void editAlgorithm();
    void populateAlgorithms(const std::vector<CenterlineAlgorithmInfo> &algorithms);
    QString algorithmDisplayName(const std::string &name) const;
    void importCalibrationForReconstruction();
    void savePointCloudFile();
    std::unique_ptr<Ui::Window> ui;
    Client client;
    QFutureWatcher<Result> watcher;
    QFutureWatcher<QString> saveWatcher;
    QThreadPool rpcPool;
    QThreadPool savePool;
    QTimer poll;
    QElapsedTimer requestClock, metricsClock, panelClock;
    std::uint64_t lastSequence = 0, lastCloudRevision = 0, previewCount = 0, lastPaintCount = 0;
    bool hasCloudRevision = false;
    double previewFps = 0, paintFps = 0, rpcMs = 0;
    QString frameRates;
    int previewMaxWidth = 320;
    Command queued;
    bool busy = false, editingCamera = false, editingMotor = false, editingAlgorithm = false;
    bool algorithmsLoaded = false;
    std::vector<CenterlineAlgorithmInfo> availableAlgorithms;
    Status state;
    std::unique_ptr<CalibrationDialog> calibrationDialog;
    std::unique_ptr<HandEyeDialog> handEyeDialog;
    std::unique_ptr<MotorDialog> motorDialog;
};
}
