#include "motor_dialog.hpp"
#include "views.hpp"
#include "ui_motor_dialog.h"
#include <QtConcurrent/QtConcurrentRun>
#include <QHideEvent>
#include <QShowEvent>
#include <QSignalBlocker>
#include <utility>

namespace luma {
namespace {
QString stageText(const std::string &stage) {
    if (stage == "outward") return QStringLiteral("扫描去程");
    if (stage == "returning") return QStringLiteral("高速回程");
    if (stage == "move") return QStringLiteral("单点定位");
    if (stage == "sweeping") return QStringLiteral("摆动中");
    return QStringLiteral("空闲");
}
}

MotorDialog::MotorDialog(Client c, QWidget *parent)
    : QDialog(parent), ui(std::make_unique<Ui::MotorDialog>()), client(std::move(c)) {
    ui->setupUi(this);
    rpcPool.setMaxThreadCount(1);
    rpcPool.setExpiryTimeout(-1);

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

    connect(ui->refreshPorts, &QPushButton::clicked, this, [this] {
        request({}, true, false);
    });
    connect(ui->applyConnect, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        request([cfg](const Client &c) {
            c.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) c.connectMotor();
        }, false, false);
    });
    connect(ui->disconnectButton, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.disconnectMotor(); }, false, false);
    });
    connect(ui->testMove, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        request([cfg](const Client &c) {
            c.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) c.connectMotor();
            c.moveMotorTo(cfg.testAngleDeg);
        }, false, false);
    });
    connect(ui->runScan, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        request([cfg](const Client &c) {
            c.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) c.connectMotor();
            c.startMotorScan();
        }, false, false);
    });
    connect(ui->stopButton, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.stopMotor(); }, false, false);
    });
    connect(ui->returnFast, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        request([cfg](const Client &c) {
            c.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) c.connectMotor();
            c.returnMotorToStartFast();
        }, false, false);
    });
    connect(ui->resetButton, &QPushButton::clicked, this, [this] {
        editing = false;
        loadedOnce = false;
        ui->errorValue->clear();
        request({}, true, false);
    });
    connect(ui->confirmButton, &QPushButton::clicked, this, [this] {
        const auto cfg = readConfig();
        editing = false;
        request([cfg](const Client &c) {
            c.configureRs485Motor(cfg);
            if (!cfg.portName.empty()) c.connectMotor();
        }, false, true);
    });
    connect(ui->closeButton, &QPushButton::clicked, this, &QDialog::accept);

    connect(&poll, &QTimer::timeout, this, [this] { request(); });
    connect(&watcher, &QFutureWatcher<Reply>::finished, this, [this] {
        busy = false;
        const auto reply = watcher.result();
        if (!reply.error.isEmpty()) {
            ui->errorValue->setText(reply.error);
            updateActions(true);
        } else {
            display(reply);
            if (reply.closeOnSuccess) {
                accept();
                return;
            }
        }
        if (queued || queuedFetchPorts) {
            auto cmd = std::exchange(queued, {});
            const bool fetch = std::exchange(queuedFetchPorts, false);
            const bool closeAfter = std::exchange(queuedCloseOnSuccess, false);
            request(std::move(cmd), fetch, closeAfter);
        }
    });
    updateActions(false);
}

MotorDialog::~MotorDialog() { rpcPool.waitForDone(); }

void MotorDialog::showEvent(QShowEvent *event) {
    QDialog::showEvent(event);
    editing = false;
    loadedOnce = false;
    ui->errorValue->clear();
    poll.start(200);
    request({}, true, false);
}

void MotorDialog::hideEvent(QHideEvent *event) {
    poll.stop();
    QDialog::hideEvent(event);
}

Rs485MotorConfig MotorDialog::readConfig() const {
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

void MotorDialog::request(Command command, bool fetchPorts, bool closeOnSuccess) {
    if (command) {
        ui->errorValue->clear();
        updateActions(false);
    }
    if (busy) {
        if (command) {
            queued = std::move(command);
            queuedFetchPorts = queuedFetchPorts || fetchPorts;
            queuedCloseOnSuccess = closeOnSuccess;
        } else if (fetchPorts) {
            queuedFetchPorts = true;
        }
        return;
    }
    busy = true;
    watcher.setFuture(QtConcurrent::run(&rpcPool, [c = client, command, fetchPorts, closeOnSuccess] {
        Reply reply;
        reply.closeOnSuccess = closeOnSuccess;
        try {
            if (command) command(c);
            reply.state = c.motorStatus();
            if (fetchPorts) {
                reply.ports = c.listSerialPorts();
                reply.hasPorts = true;
            }
        } catch (const std::exception &e) {
            auto reason = QString::fromUtf8(e.what());
            reason.remove("-32603: internal server error: ");
            reply.error = reason;
        }
        return reply;
    }));
}

void MotorDialog::populatePorts(const std::string &selectedPort) {
    const QSignalBlocker blocker(ui->portCombo);
    const QString target = QString::fromStdString(selectedPort);
    ui->portCombo->clear();
    const bool onlyCh340 = ui->ch340Only->isChecked();
    for (const auto &info : cachedPorts) {
        if (onlyCh340 && !info.ch340) continue;
        const QString port = QString::fromStdString(info.portName);
        const QString desc = QString::fromStdString(info.description);
        const QString label = desc.isEmpty() ? port : QString("%1  (%2)").arg(port, desc);
        ui->portCombo->addItem(label, port);
    }
    if (!target.isEmpty()) {
        int index = ui->portCombo->findData(target);
        if (index < 0) {
            ui->portCombo->addItem(target + QStringLiteral("  (已配置)"), target);
            index = ui->portCombo->count() - 1;
        }
        ui->portCombo->setCurrentIndex(index);
    } else if (ui->portCombo->count() > 0) {
        ui->portCombo->setCurrentIndex(0);
    }
}

void MotorDialog::display(const Reply &reply) {
    state = reply.state;
    if (reply.hasPorts) {
        cachedPorts = reply.ports;
        populatePorts(editing ? readConfig().portName : state.rs485.portName);
    }
    const bool rs485 = state.source == "rs485";
    ui->modeValue->setText(rs485
        ? QString::fromStdString(state.mode)
        : QStringLiteral("模拟振镜（如需启用 RS485 电机，请编辑 config/camera.ini 中 [motor] source=rs485 并重启）"));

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
        const QString conn = state.connected ? QStringLiteral("已连接") : QStringLiteral("未连接");
        const QString port = state.rs485.portName.empty()
            ? QStringLiteral("未选择串口") : QString::fromStdString(state.rs485.portName);
        ui->statusValue->setText(QString("%1 · %2 · %3 · 理论角度 %4°")
            .arg(port, conn, stageText(state.stage)).arg(state.angleDeg, 0, 'f', 2));
    } else {
        ui->statusValue->setText(QString("模拟模式 · %1 · 当前角度 %2°")
            .arg(stageText(state.stage)).arg(state.angleDeg, 0, 'f', 2));
    }

    if (!state.fault.empty())
        ui->errorValue->setText(QString::fromStdString(state.fault));
    else if (ui->errorValue->text().isEmpty() || state.connected)
        ui->errorValue->clear();

    updateActions(true);
}

void MotorDialog::updateActions(bool available) {
    const bool rs485 = state.source == "rs485";
    const bool editable = available && rs485;
    for (auto *w : std::initializer_list<QWidget *>{ui->portCombo, ui->ch340Only, ui->baudSpin,
                                                    ui->addressSpin, ui->speedSpin, ui->startSpin,
                                                    ui->endSpin, ui->testSpin})
        w->setEnabled(editable);
    ui->refreshPorts->setEnabled(available);
    ui->applyConnect->setEnabled(editable);
    ui->disconnectButton->setEnabled(editable && state.connected);
    ui->testMove->setEnabled(editable);
    ui->runScan->setEnabled(editable);
    ui->stopButton->setEnabled(editable && state.connected);
    ui->returnFast->setEnabled(editable);
    ui->resetButton->setEnabled(available);
    ui->confirmButton->setEnabled(editable);
}
}
