#pragma once
#include "session.hpp"
#include <QElapsedTimer>
#include <QTimer>
#include <QWidget>
#include <functional>
#include <memory>

namespace Ui { class CaptureWindow; }

namespace luma::capture {
class CaptureMotorDialog;

class CaptureWindow final : public QWidget {
public:
    explicit CaptureWindow(CaptureEngine &engine, QWidget *parent = nullptr);
    ~CaptureWindow() override;

protected:
    void closeEvent(QCloseEvent *event) override;

private:
    SaveConfig readSaveConfig() const;
    void applySaveConfigToUi(const SaveConfig &cfg);
    void updateNamingPreview();
    void refresh();
    void openMotorDialog();
    void openOutputFolder();
    bool runOnEngine(const std::function<void()> &fn);

    std::unique_ptr<Ui::CaptureWindow> ui;
    CaptureEngine &engine;
    QTimer poll;
    QElapsedTimer fpsClock;
    std::uint64_t lastPreviewSeq = 0;
    std::uint64_t previewFrames = 0;
    double previewFps = 0.0;
    bool editingCamera = false;
    bool cameraLoaded = false;
    bool wasRecordingOrFlushing = false;
    CaptureSnapshot latest;
    std::unique_ptr<CaptureMotorDialog> motorDialog;
};

}
