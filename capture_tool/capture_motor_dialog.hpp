#pragma once
#include "session.hpp"
#include <QDialog>
#include <QTimer>
#include <memory>
#include <vector>

namespace Ui { class MotorDialog; }

namespace luma::capture {

class CaptureMotorDialog final : public QDialog {
public:
    explicit CaptureMotorDialog(CaptureEngine &engine, QWidget *parent = nullptr);
    ~CaptureMotorDialog() override;

protected:
    void showEvent(QShowEvent *event) override;
    void hideEvent(QHideEvent *event) override;

private:
    Rs485MotorConfig readConfig() const;
    void refreshPorts();
    void populatePorts(const std::string &selectedPort);
    void refreshStatus();
    void updateActions();
    bool runOnEngine(const std::function<void()> &fn);

    std::unique_ptr<Ui::MotorDialog> ui;
    CaptureEngine &engine;
    QTimer poll;
    MotorState state;
    std::vector<SerialPortInfo> cachedPorts;
    bool editing = false;
    bool loadedOnce = false;
};

}
