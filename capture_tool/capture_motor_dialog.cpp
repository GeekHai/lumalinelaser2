#include "capture_motor_dialog.hpp"
#include "../ui/views.hpp"
#include "ui_motor_dialog.h"
#include <QHideEvent>
#include <QMetaObject>
#include <QShowEvent>
#include <QSignalBlocker>
#include <exception>

namespace luma::capture {
namespace {
QString stageText(const std::string &stage) {
    if (stage == "outward") return QStringLiteral("扫描去程");
    if (stage == "returning") return QStringLiteral("高速回程");
    if (stage == "move") return QStringLiteral("单点定位");
    if (stage == "sweeping") return QStringLiteral("摆动中");
    return QStringLiteral("空闲");
}
}

CaptureMotorDialog::CaptureMotorDialog(CaptureEngine &eng, QWidget *parent)
    : QDialog(parent), ui(std::make_unique<Ui::MotorDialog>()), engine(eng) {
    ui->setupUi(this);

    ui->refreshPorts->setIcon(icon("rotate-ccw"));
    ui->applyConnect->setIcon(icon("check", "#ffffff"));
    ui->runScan->setIcon(icon("play", "#ffffff"));
    ui->stopButton->setIcon(icon("pause"));
    ui->returnFast->setIcon(icon("rotate-ccw"));
    ui->confirmButton->setIcon(icon("check", "#ffffff"));

    for (auto *spin : {ui->baudSpin, ui->addressSpin})
        connect(spin, qOverload<int>(&QSpinBox::valueChanged), this, [this] { editing = true; });
    for (auto *spin : {ui->speedSpin, ui->startSpin, ui->endSpin, ui->testSpin}) {
        spin->setKeyboardTracking(false);
        connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { editing = true; });
    }
    connect(ui->portCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { editing = true; });
    connect(ui->ch340Only, &QCheckBox::toggled, this, [this] {
        populatePorts(readConfig().portName);
    });

    connect(ui->refreshPorts, &QPushButton::clicked, this, &CaptureMotorDialog::refreshPorts);
    connect(ui->applyConnect, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        if (runOnEngine([&] {
            engine.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) engine.connectMotor();
        })) refreshStatus();
    });
    connect(ui->disconnectButton, &QPushButton::clicked, this, [this] {
        if (runOnEngine([&] { engine.disconnectMotor(); })) refreshStatus();
    });
    connect(ui->testMove, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        if (runOnEngine([&] {
            engine.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) engine.connectMotor();
            engine.moveMotorTo(cfg.testAngleDeg);
        })) refreshStatus();
    });
    connect(ui->runScan, &QPushButton::clicked, this, [this] {
        // 本窗口仅做电机空跑调试；正式采图请使用主界面的「启动扫描并采图」
        const auto cfg = readConfig();
        editing = false;
        if (runOnEngine([&] {
            engine.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) engine.connectMotor();
            engine.moveMotorTo(cfg.endAngleDeg);
        })) refreshStatus();
    });
    ui->runScan->setText("定位到终止角");
    connect(ui->stopButton, &QPushButton::clicked, this, [this] {
        if (runOnEngine([&] { engine.stopMotor(); })) refreshStatus();
    });
    connect(ui->returnFast, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        if (runOnEngine([&] {
            engine.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) engine.connectMotor();
            engine.returnMotorToStartFast();
        })) refreshStatus();
    });
    connect(ui->resetButton, &QPushButton::clicked, this, [this] {
        editing = false;
        loadedOnce = false;
        ui->errorValue->clear();
        refreshPorts();
        refreshStatus();
    });
    connect(ui->confirmButton, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        if (runOnEngine([&] {
            engine.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) engine.connectMotor();
        })) accept();
    });
    connect(ui->closeButton, &QPushButton::clicked, this, &QDialog::accept);
    connect(&poll, &QTimer::timeout, this, &CaptureMotorDialog::refreshStatus);
}

CaptureMotorDialog::~CaptureMotorDialog() = default;

void CaptureMotorDialog::showEvent(QShowEvent *event) {
    QDialog::showEvent(event);
    editing = false;
    loadedOnce = false;
    ui->errorValue->clear();
    refreshPorts();
    refreshStatus();
    poll.start(200);
}

void CaptureMotorDialog::hideEvent(QHideEvent *event) {
    poll.stop();
    QDialog::hideEvent(event);
}

Rs485MotorConfig CaptureMotorDialog::readConfig() const {
    Rs485MotorConfig cfg;
    cfg.portName = ui->portCombo->currentData().toString().toStdString();
    if (cfg.portName.empty()) cfg.portName = ui->portCombo->currentText().trimmed().toStdString();
    cfg.baudRate = ui->baudSpin->value();
    cfg.deviceAddress = ui->addressSpin->value();
    cfg.speedDegPerSec = ui->speedSpin->value();
    cfg.startAngleDeg = ui->startSpin->value();
    cfg.endAngleDeg = ui->endSpin->value();
    cfg.testAngleDeg = ui->testSpin->value();
    return cfg;
}

bool CaptureMotorDialog::runOnEngine(const std::function<void()> &fn) {
    std::exception_ptr failure;
    QMetaObject::invokeMethod(&engine, [&] {
        try { fn(); } catch (...) { failure = std::current_exception(); }
    }, Qt::BlockingQueuedConnection);
    if (failure) {
        try { std::rethrow_exception(failure); }
        catch (const std::exception &e) { ui->errorValue->setText(QString::fromUtf8(e.what())); }
        return false;
    }
    ui->errorValue->clear();
    return true;
}

void CaptureMotorDialog::refreshPorts() {
    std::vector<SerialPortInfo> ports;
    if (runOnEngine([&] { ports = engine.listSerialPorts(); })) {
        cachedPorts = std::move(ports);
        populatePorts(editing ? readConfig().portName : state.rs485.portName);
    }
}

void CaptureMotorDialog::populatePorts(const std::string &selectedPort) {
    const QSignalBlocker blocker(ui->portCombo);
    const QString target = QString::fromStdString(selectedPort);
    ui->portCombo->clear();
    const bool onlyCh340 = ui->ch340Only->isChecked();
    for (const auto &info : cachedPorts) {
        if (onlyCh340 && !info.ch340) continue;
        const QString port = QString::fromStdString(info.portName);
        const QString desc = QString::fromStdString(info.description);
        ui->portCombo->addItem(desc.isEmpty() ? port : QString("%1  (%2)").arg(port, desc), port);
    }
    if (!target.isEmpty()) {
        int idx = ui->portCombo->findData(target);
        if (idx < 0) {
            ui->portCombo->addItem(target + QStringLiteral("  (已配置)"), target);
            idx = ui->portCombo->count() - 1;
        }
        ui->portCombo->setCurrentIndex(idx);
    } else if (ui->portCombo->count() > 0) {
        ui->portCombo->setCurrentIndex(0);
    }
}

void CaptureMotorDialog::refreshStatus() {
    const auto snap = engine.snapshot(0);
    state = snap.motorState;
    const bool rs485 = state.source == "rs485";
    ui->modeValue->setText(rs485
        ? QString::fromStdString(state.mode)
        : QStringLiteral("模拟振镜（如需 RS485，请设置 config/camera.ini 中 [motor] source=rs485 并重启）"));

    if (!editing && !loadedOnce && rs485) {
        QSignalBlocker a(ui->baudSpin), b(ui->addressSpin), c(ui->speedSpin),
                       d(ui->startSpin), e(ui->endSpin), f(ui->testSpin);
        ui->baudSpin->setValue(state.rs485.baudRate);
        ui->addressSpin->setValue(state.rs485.deviceAddress);
        ui->speedSpin->setValue(state.rs485.speedDegPerSec);
        ui->startSpin->setValue(state.rs485.startAngleDeg);
        ui->endSpin->setValue(state.rs485.endAngleDeg);
        ui->testSpin->setValue(state.rs485.testAngleDeg);
        populatePorts(state.rs485.portName);
        loadedOnce = true;
    }

    if (rs485) {
        const QString port = state.rs485.portName.empty()
            ? QStringLiteral("未选择串口") : QString::fromStdString(state.rs485.portName);
        ui->statusValue->setText(QString("%1 · %2 · %3 · 理论角度 %4°")
            .arg(port, state.connected ? QStringLiteral("已连接") : QStringLiteral("未连接"),
                 stageText(state.stage))
            .arg(state.angleDeg, 0, 'f', 2));
    } else {
        ui->statusValue->setText(QString("模拟模式 · %1 · 当前角度 %2°")
            .arg(stageText(state.stage)).arg(state.angleDeg, 0, 'f', 2));
    }

    if (!state.fault.empty()) ui->errorValue->setText(QString::fromStdString(state.fault));
    updateActions();
}

void CaptureMotorDialog::updateActions() {
    const bool rs485 = state.source == "rs485";
    for (auto *w : std::initializer_list<QWidget *>{ui->portCombo, ui->ch340Only, ui->baudSpin,
                                                    ui->addressSpin, ui->speedSpin, ui->startSpin,
                                                    ui->endSpin, ui->testSpin, ui->applyConnect,
                                                    ui->testMove, ui->runScan, ui->returnFast, ui->confirmButton})
        w->setEnabled(rs485);
    ui->disconnectButton->setEnabled(rs485 && state.connected);
    ui->stopButton->setEnabled(rs485 && state.connected);
}

}
