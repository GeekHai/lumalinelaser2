#include "handeye_dialog.hpp"
#include "ui_handeye_dialog.h"
#include <QFile>
#include <QFileDialog>
#include <QHeaderView>
#include <QMessageBox>
#include <QSignalBlocker>
#include <QtConcurrent/QtConcurrentRun>
#include <iomanip>
#include <sstream>
#include <utility>

namespace luma {
namespace {

QString formatPoseLine(const RobotPose &p) {
    if (!p.valid) return QStringLiteral("无有效位姿");
    return QStringLiteral("[%1]  X:%2  Y:%3  Z:%4 mm  |  Rx:%5  Ry:%6  Rz:%7 °")
        .arg(p.poseFrame == "tcp" ? "TCP" : "法兰")
        .arg(p.xMm, 0, 'f', 2).arg(p.yMm, 0, 'f', 2).arg(p.zMm, 0, 'f', 2)
        .arg(p.rxDeg, 0, 'f', 2).arg(p.ryDeg, 0, 'f', 2).arg(p.rzDeg, 0, 'f', 2);
}

QString formatVec3(const std::vector<double> &v) {
    if (v.size() < 3) return QStringLiteral("—");
    return QStringLiteral("(%1, %2, %3) mm")
        .arg(v[0], 0, 'f', 2).arg(v[1], 0, 'f', 2).arg(v[2], 0, 'f', 2);
}

QString methodKey(int index) {
    switch (index) {
    case 1: return "park";
    case 2: return "horaud";
    case 3: return "andreff";
    case 4: return "daniilidis";
    default: return "tsai";
    }
}

int methodIndex(const std::string &key) {
    if (key == "park") return 1;
    if (key == "horaud") return 2;
    if (key == "andreff") return 3;
    if (key == "daniilidis") return 4;
    return 0;
}

QString patternKey(int index) {
    if (index == 1) return "symmetric_circles";
    if (index == 2) return "asymmetric_circles";
    return "chessboard";
}

int patternIndex(const std::string &key) {
    if (key == "symmetric_circles") return 1;
    if (key == "asymmetric_circles") return 2;
    return 0;
}

} // namespace

HandEyeDialog::HandEyeDialog(Client c, QWidget *parent)
    : QDialog(parent), ui(std::make_unique<Ui::HandEyeDialog>()), client(std::move(c)) {
    ui->setupUi(this);
    rpcPool.setMaxThreadCount(1);
    rpcPool.setExpiryTimeout(-1);

    ui->samplesTable->setColumnCount(5);
    ui->samplesTable->setHorizontalHeaderLabels({"#", "机械臂 X/Y/Z (mm)", "Rx/Ry/Rz (°)", "重投影(px)", "角点数"});
    ui->samplesTable->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    ui->samplesTable->horizontalHeader()->setStretchLastSection(true);

    ui->verifyTable->setColumnCount(5);
    ui->verifyTable->setHorizontalHeaderLabels({"#", "角点", "相机坐标 (mm)", "基坐标 (mm)", "重投影(px)"});
    ui->verifyTable->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    ui->verifyTable->horizontalHeader()->setStretchLastSection(true);

    // 标记正在编辑，避免后台轮询覆盖用户输入
    for (auto *w : std::initializer_list<QWidget *>{ui->robotSource, ui->robotHost, ui->robotPort,
                                                     ui->robotUser, ui->robotPass, ui->poseFrame}) {
        if (auto *cb = qobject_cast<QComboBox *>(w))
            connect(cb, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { editingRobot = true; });
        else if (auto *le = qobject_cast<QLineEdit *>(w))
            connect(le, &QLineEdit::textEdited, this, [this] { editingRobot = true; });
        else if (auto *sb = qobject_cast<QSpinBox *>(w))
            connect(sb, qOverload<int>(&QSpinBox::valueChanged), this, [this] { editingRobot = true; });
    }
    for (auto *cb : {ui->handEyeMode, ui->cameraEye, ui->solverMethod, ui->boardPattern, ui->circlePolarity})
        connect(cb, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] {
            editingOptions = true;
            ui->circlePolarity->setEnabled(ui->boardPattern->currentIndex() != 0);
        });
    ui->circlePolarity->setEnabled(false);
    for (auto *sb : {ui->boardCols, ui->boardRows, ui->requiredSamples})
        connect(sb, qOverload<int>(&QSpinBox::valueChanged), this, [this] { editingOptions = true; });
    connect(ui->boardSpacing, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { editingOptions = true; });

    connect(ui->viewModeCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { displayImage(); });

    connect(ui->connectRobotBtn, &QPushButton::clicked, this, [this] {
        const auto cfg = robotConfig();
        editingRobot = false;
        request([cfg](const Client &cl) {
            cl.configureRobot(cfg);
            // configureRobot 是异步任务，先等状态空闲再连接
            for (int i = 0; i < 60 && cl.handEyeStatus().busy; ++i) QThread::msleep(20);
            cl.connectRobot();
        });
    });
    connect(ui->disconnectRobotBtn, &QPushButton::clicked, this, [this] {
        request([](const Client &cl) { cl.disconnectRobot(); });
    });
    connect(ui->refreshPoseBtn, &QPushButton::clicked, this, [this] {
        const auto cfg = robotConfig();
        editingRobot = false;
        request([cfg](const Client &cl) {
            cl.configureRobot(cfg);
            for (int i = 0; i < 60 && cl.handEyeStatus().busy; ++i) QThread::msleep(20);
            cl.refreshRobotPose();
        });
    });
    connect(ui->applyOptionsBtn, &QPushButton::clicked, this, [this] {
        const auto opt = handEyeOptions();
        editingOptions = false;
        request([opt](const Client &cl) { cl.configureHandEye(opt); });
    });
    connect(ui->importCamYamlBtn, &QPushButton::clicked, this, &HandEyeDialog::importCameraYaml);
    connect(ui->captureBtn, &QPushButton::clicked, this, [this] {
        const auto opt = handEyeOptions();
        const bool needOpt = editingOptions;
        editingOptions = false;
        request([opt, needOpt](const Client &cl) {
            if (needOpt) {
                cl.configureHandEye(opt);
                for (int i = 0; i < 60 && cl.handEyeStatus().busy; ++i) QThread::msleep(20);
            }
            cl.captureHandEyeSample();
        });
    });
    connect(ui->undoBtn, &QPushButton::clicked, this, [this] {
        request([](const Client &cl) { cl.removeHandEyeSample(); });
    });
    connect(ui->clearBtn, &QPushButton::clicked, this, [this] {
        request([](const Client &cl) { cl.clearHandEyeSamples(); });
    });
    connect(ui->solveBtn, &QPushButton::clicked, this, [this] {
        const auto opt = handEyeOptions();
        const bool needOpt = editingOptions;
        editingOptions = false;
        request([opt, needOpt](const Client &cl) {
            if (needOpt) {
                cl.configureHandEye(opt);
                for (int i = 0; i < 60 && cl.handEyeStatus().busy; ++i) QThread::msleep(20);
            }
            cl.runHandEyeCalibration();
        });
    });
    connect(ui->importHeYamlBtn, &QPushButton::clicked, this, &HandEyeDialog::importHandEyeYaml);
    connect(ui->exportHeYamlBtn, &QPushButton::clicked, this, &HandEyeDialog::exportHandEyeYaml);
    connect(ui->verifyCaptureBtn, &QPushButton::clicked, this, [this] {
        const int idx = ui->verifyCornerIndex->value();
        request([idx](const Client &cl) { cl.captureHandEyeVerify(idx); });
    });
    connect(ui->verifyClearBtn, &QPushButton::clicked, this, [this] {
        request([](const Client &cl) { cl.clearHandEyeVerify(); });
    });

    connect(&watcher, &QFutureWatcher<Reply>::finished, this, [this] {
        busy = false;
        display(watcher.result());
        if (queued) {
            auto next = std::move(queued);
            queued = {};
            request(std::move(next));
        }
    });
    poll.setInterval(350);
    connect(&poll, &QTimer::timeout, this, [this] {
        if (!busy) request();
    });
}

HandEyeDialog::~HandEyeDialog() {
    poll.stop();
    watcher.waitForFinished();
}

void HandEyeDialog::showEvent(QShowEvent *event) {
    QDialog::showEvent(event);
    poll.start();
    request();
}

void HandEyeDialog::hideEvent(QHideEvent *event) {
    poll.stop();
    QDialog::hideEvent(event);
}

RobotConfig HandEyeDialog::robotConfig() const {
    RobotConfig c;
    c.source = (ui->robotSource->currentIndex() == 1) ? "simulator" : "aubo_arcs";
    c.host = ui->robotHost->text().trimmed().toStdString();
    c.port = ui->robotPort->value();
    c.username = ui->robotUser->text().trimmed().toStdString();
    c.password = ui->robotPass->text().toStdString();
    c.poseFrame = (ui->poseFrame->currentIndex() == 1) ? "tcp" : "flange";
    return c;
}

HandEyeOptions HandEyeDialog::handEyeOptions() const {
    HandEyeOptions o;
    o.mode = (ui->handEyeMode->currentIndex() == 1) ? "eye_to_hand" : "eye_in_hand";
    o.cameraEye = (ui->cameraEye->currentIndex() == 1) ? "right" : "left";
    o.method = methodKey(ui->solverMethod->currentIndex()).toStdString();
    o.pattern = patternKey(ui->boardPattern->currentIndex()).toStdString();
    o.lightCirclesOnDark = (ui->circlePolarity->currentIndex() == 1);
    o.columns = ui->boardCols->value();
    o.rows = ui->boardRows->value();
    o.spacingMm = ui->boardSpacing->value();
    o.requiredSamples = ui->requiredSamples->value();
    return o;
}

void HandEyeDialog::request(Command command) {
    if (busy) {
        if (command) queued = std::move(command);
        return;
    }
    busy = true;
    const auto knownRev = revision;
    const bool needLive = (ui->viewModeCombo->currentIndex() != 2);
    const auto c = client;
    watcher.setFuture(QtConcurrent::run(&rpcPool, [c, command = std::move(command), knownRev, needLive] {
        Reply reply;
        try {
            if (command) command(c);
            reply.state = c.handEyeStatus();
            if (reply.state.revision != knownRev) {
                reply.annotatedPreview = c.handEyePreview();
                reply.imageChanged = true;
            }
            if (needLive) {
                reply.livePreview = c.preview(960);
                reply.hasLivePreview = true;
            }
        } catch (const std::exception &e) {
            reply.error = QString::fromUtf8(e.what());
        }
        return reply;
    }));
}

void HandEyeDialog::display(const Reply &reply) {
    if (!reply.error.isEmpty()) {
        ui->errorMessage->setText(reply.error);
        updateActions(false);
        return;
    }
    state = reply.state;
    revision = state.revision;
    if (reply.imageChanged) samplePreview = reply.annotatedPreview;
    if (reply.hasLivePreview) livePreview = reply.livePreview;

    if (first || !editingRobot) {
        const QSignalBlocker b1(ui->robotSource), b2(ui->robotHost), b3(ui->robotPort),
            b4(ui->robotUser), b5(ui->robotPass), b6(ui->poseFrame);
        ui->robotSource->setCurrentIndex(state.robot.config.source == "simulator" ? 1 : 0);
        ui->robotHost->setText(QString::fromStdString(state.robot.config.host));
        ui->robotPort->setValue(state.robot.config.port);
        ui->robotUser->setText(QString::fromStdString(state.robot.config.username));
        ui->robotPass->setText(QString::fromStdString(state.robot.config.password));
        ui->poseFrame->setCurrentIndex(state.robot.config.poseFrame == "tcp" ? 1 : 0);
    }
    if (first || !editingOptions) {
        const QSignalBlocker b1(ui->handEyeMode), b2(ui->cameraEye), b3(ui->solverMethod),
            b4(ui->boardCols), b5(ui->boardRows), b6(ui->boardSpacing), b7(ui->requiredSamples),
            b8(ui->boardPattern), b9(ui->circlePolarity);
        ui->handEyeMode->setCurrentIndex(state.options.mode == "eye_to_hand" ? 1 : 0);
        ui->cameraEye->setCurrentIndex(state.options.cameraEye == "right" ? 1 : 0);
        ui->solverMethod->setCurrentIndex(methodIndex(state.options.method));
        ui->boardPattern->setCurrentIndex(patternIndex(state.options.pattern));
        ui->circlePolarity->setCurrentIndex(state.options.lightCirclesOnDark ? 1 : 0);
        ui->circlePolarity->setEnabled(state.options.pattern != "chessboard");
        ui->boardCols->setValue(state.options.columns);
        ui->boardRows->setValue(state.options.rows);
        ui->boardSpacing->setValue(state.options.spacingMm);
        ui->requiredSamples->setValue(state.options.requiredSamples);
    }
    first = false;

    const int maxCorner = std::max(0, state.options.columns * state.options.rows - 1);
    ui->verifyCornerIndex->setMaximum(maxCorner);

    if (state.robot.connected) {
        ui->robotPoseLabel->setText(QStringLiteral("已连接 %1 (%2)  |  %3")
            .arg(QString::fromStdString(state.robot.robotName))
            .arg(QString::fromStdString(state.robot.robotMode))
            .arg(formatPoseLine(state.robot.pose)));
    } else {
        ui->robotPoseLabel->setText(QStringLiteral("未连接  |  %1")
            .arg(QString::fromStdString(state.robot.fault.empty() ? state.robot.message : state.robot.fault)));
    }

    ui->intrinsicsLabel->setText(QString::fromStdString(state.intrinsicsSummary));
    ui->statusMessage->setText(QString::fromStdString(state.message));
    ui->errorMessage->setText(QString::fromStdString(state.error));

    updateTables();
    updateResultAndVerify();
    displayImage();
    updateActions(true);
}

void HandEyeDialog::displayImage() {
    const int mode = ui->viewModeCombo->currentIndex();
    const bool useSample = (mode == 2) || (mode == 0 && samplePreview.frame.width > 0);
    const Preview &chosen = useSample ? samplePreview : livePreview;
    const auto &f = chosen.frame;
    if (f.width <= 0 || f.height <= 0) {
        ui->previewView->setFrame({}, false);
        return;
    }
    const bool wantRight = (state.options.cameraEye == "right") && !f.right.empty();
    ui->previewView->setFrame(f, wantRight);
}

void HandEyeDialog::updateTables() {
    ui->samplesTable->setRowCount(static_cast<int>(state.samples.size()));
    for (int i = 0; i < static_cast<int>(state.samples.size()); ++i) {
        const auto &s = state.samples[i];
        ui->samplesTable->setItem(i, 0, new QTableWidgetItem(QString::number(s.index)));
        ui->samplesTable->setItem(i, 1, new QTableWidgetItem(QStringLiteral("%1, %2, %3")
            .arg(s.robotPose.xMm, 0, 'f', 2).arg(s.robotPose.yMm, 0, 'f', 2).arg(s.robotPose.zMm, 0, 'f', 2)));
        ui->samplesTable->setItem(i, 2, new QTableWidgetItem(QStringLiteral("%1, %2, %3")
            .arg(s.robotPose.rxDeg, 0, 'f', 2).arg(s.robotPose.ryDeg, 0, 'f', 2).arg(s.robotPose.rzDeg, 0, 'f', 2)));
        ui->samplesTable->setItem(i, 3, new QTableWidgetItem(
            s.reprojErrorPx > 0 ? QString::number(s.reprojErrorPx, 'f', 3) : QStringLiteral("—")));
        ui->samplesTable->setItem(i, 4, new QTableWidgetItem(QString::number(s.cornerCount)));
    }

    const auto &vs = state.verify.samples;
    ui->verifyTable->setRowCount(static_cast<int>(vs.size()));
    for (int i = 0; i < static_cast<int>(vs.size()); ++i) {
        const auto &v = vs[i];
        ui->verifyTable->setItem(i, 0, new QTableWidgetItem(QString::number(v.sampleIndex)));
        ui->verifyTable->setItem(i, 1, new QTableWidgetItem(QString::number(v.cornerIndex)));
        ui->verifyTable->setItem(i, 2, new QTableWidgetItem(formatVec3(v.camPointMm)));
        ui->verifyTable->setItem(i, 3, new QTableWidgetItem(formatVec3(v.basePointMm)));
        ui->verifyTable->setItem(i, 4, new QTableWidgetItem(QString::number(v.reprojErrorPx, 'f', 3)));
    }
}

void HandEyeDialog::updateResultAndVerify() {
    if (!state.hasResult) {
        ui->resultText->clear();
    } else {
        const auto &r = state.result;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << (r.mode == "eye_to_hand" ? "Eye-to-Hand  H = T_base_cam" : "Eye-in-Hand  H = T_tool_cam")
            << "  [" << r.cameraEye << " / " << r.poseFrame << " / " << r.method << "]\n"
            << "样本=" << r.samples
            << "  重投影RMS=" << r.reprojRmsPx << " px\n"
            << "自检一致性: 平移RMS=" << r.transRmsMm << " mm (Max " << r.transMaxMm << ")"
            << "  旋转RMS=" << r.rotRmsDeg << " deg (Max " << r.rotMaxDeg << ")\n"
            << "T = [" << r.txMm << ", " << r.tyMm << ", " << r.tzMm << "] mm  "
            << "RPY = [" << r.rxDeg << ", " << r.ryDeg << ", " << r.rzDeg << "] deg\n";
        if (r.H.rows == 4 && r.H.cols == 4 && r.H.data.size() == 16) {
            oss << "H (4x4, mm):\n";
            for (int row = 0; row < 4; ++row) {
                oss << "  [";
                for (int col = 0; col < 4; ++col) {
                    oss << std::setw(10) << r.H.data[row * 4 + col];
                    if (col < 3) oss << ",";
                }
                oss << " ]\n";
            }
        }
        ui->resultText->setPlainText(QString::fromStdString(oss.str()));
    }

    if (state.verify.hasLatest) {
        ui->verifyBaseLabel->setText(QStringLiteral("角点 #%1 基坐标（戳点核对）：%2   [相机系: %3]")
            .arg(state.verify.cornerIndex)
            .arg(formatVec3(state.verify.latestBaseMm))
            .arg(formatVec3(state.verify.latestCamMm)));
        ui->verifyStatsLabel->setText(QStringLiteral(
            "多姿态不动点一致性（%1 组）\n"
            "均值: %2\n"
            "标准差 (X/Y/Z): (%3, %4, %5) mm  |  3D RMS: %6 mm  |  最大极差: %7 mm")
            .arg(state.verify.samples.size())
            .arg(formatVec3(state.verify.meanBaseMm))
            .arg(state.verify.stdBaseMm.size() >= 3 ? state.verify.stdBaseMm[0] : 0.0, 0, 'f', 3)
            .arg(state.verify.stdBaseMm.size() >= 3 ? state.verify.stdBaseMm[1] : 0.0, 0, 'f', 3)
            .arg(state.verify.stdBaseMm.size() >= 3 ? state.verify.stdBaseMm[2] : 0.0, 0, 'f', 3)
            .arg(state.verify.rmsMm, 0, 'f', 3)
            .arg(state.verify.maxRangeMm, 0, 'f', 3));
    } else {
        ui->verifyBaseLabel->setText(QStringLiteral("当前角点基坐标（戳点核对）：—"));
        ui->verifyStatsLabel->setText(QStringLiteral("多姿态不动点一致性：尚无验证样本（建议变换 5~10 个不同姿态拍摄同一角点）"));
    }
}

void HandEyeDialog::updateActions(bool available) {
    const bool idle = available && !state.busy;
    ui->connectRobotBtn->setEnabled(idle);
    ui->disconnectRobotBtn->setEnabled(idle && state.robot.connected);
    ui->refreshPoseBtn->setEnabled(idle && state.robot.connected);
    ui->applyOptionsBtn->setEnabled(idle);
    ui->importCamYamlBtn->setEnabled(idle);
    ui->captureBtn->setEnabled(idle && state.robot.connected);
    ui->undoBtn->setEnabled(idle && !state.samples.empty());
    ui->clearBtn->setEnabled(idle && !state.samples.empty());
    ui->solveBtn->setEnabled(idle && state.samples.size() >= 3 && state.hasCameraIntrinsics);
    ui->importHeYamlBtn->setEnabled(idle);
    ui->exportHeYamlBtn->setEnabled(available && state.hasResult);
    ui->verifyCaptureBtn->setEnabled(idle && state.robot.connected && state.hasResult && state.hasCameraIntrinsics);
    ui->verifyClearBtn->setEnabled(idle && !state.verify.samples.empty());
}

void HandEyeDialog::importCameraYaml() {
    const QString path = QFileDialog::getOpenFileName(this, "导入相机标定 YAML", {}, "YAML (*.yml *.yaml);;所有文件 (*)");
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, "导入失败", "无法读取文件: " + path);
        return;
    }
    const auto text = file.readAll().toStdString();
    request([text](const Client &cl) { cl.importHandEyeCameraCalibration(text); });
}

void HandEyeDialog::importHandEyeYaml() {
    const QString path = QFileDialog::getOpenFileName(this, "导入手眼标定 YAML", {}, "YAML (*.yml *.yaml);;所有文件 (*)");
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, "导入失败", "无法读取文件: " + path);
        return;
    }
    const auto text = file.readAll().toStdString();
    request([text](const Client &cl) { cl.importHandEyeCalibration(text); });
}

void HandEyeDialog::exportHandEyeYaml() {
    if (!state.hasResult || state.result.yaml.empty()) return;
    const QString path = QFileDialog::getSaveFileName(this, "导出手眼标定 YAML", "hand_eye_calibration.yml", "YAML (*.yml *.yaml)");
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        QMessageBox::warning(this, "导出失败", "无法写入文件: " + path);
        return;
    }
    file.write(QByteArray::fromStdString(state.result.yaml));
    ui->statusMessage->setText("已导出手眼标定结果到：" + path);
}

} // namespace luma
