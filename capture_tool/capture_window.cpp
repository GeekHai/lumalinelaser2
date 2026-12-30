#include "capture_window.hpp"
#include "capture_motor_dialog.hpp"
#include "../ui/views.hpp"
#include "ui_capture_window.h"
#include <QCloseEvent>
#include <QDesktopServices>
#include <QDir>
#include <QFileDialog>
#include <QMessageBox>
#include <QMetaObject>
#include <QSignalBlocker>
#include <QUrl>
#include <exception>

namespace luma::capture {
namespace {
QString stageText(const std::string &stage) {
    if (stage == "outward") return QStringLiteral("扫描去程");
    if (stage == "returning") return QStringLiteral("高速回程");
    if (stage == "move") return QStringLiteral("单点定位");
    if (stage == "sweeping") return QStringLiteral("摆动采图中");
    return QStringLiteral("空闲");
}
}

CaptureWindow::CaptureWindow(CaptureEngine &eng, QWidget *parent)
    : QWidget(parent), ui(std::make_unique<Ui::CaptureWindow>()), engine(eng) {
    ui->setupUi(this);
    setWindowIcon(icon("camera", "#078c81", 32));
    ui->logo->setPixmap(icon("camera", "#6ce0c8", 30).pixmap(30, 30));
    ui->previewIcon->setPixmap(icon("camera").pixmap(18, 18));
    ui->cameraIcon->setPixmap(icon("camera").pixmap(18, 18));
    ui->motorIcon->setPixmap(icon("move-horizontal").pixmap(18, 18));
    ui->saveIcon->setPixmap(icon("box").pixmap(18, 18));
    ui->activityIcon->setPixmap(icon("activity").pixmap(18, 18));
    ui->motorConfig->setIcon(icon("move-horizontal", "#d6eae9"));
    ui->openFolder->setIcon(icon("book-open", "#d6eae9"));
    ui->applyCamera->setIcon(icon("check"));
    ui->resetCamera->setIcon(icon("rotate-ccw"));
    ui->scanButton->setIcon(icon("play", "#ffffff"));

    // 载入上次保存的存储与命名配置
    applySaveConfigToUi(engine.loadSavedCaptureConfig());
    updateNamingPreview();

    for (auto *spin : {ui->exposure, ui->gain, ui->fps}) {
        connect(spin, qOverload<int>(&QSpinBox::valueChanged), this, [this] {
            editingCamera = true;
            ui->applyCamera->setEnabled(true);
            ui->resetCamera->setEnabled(true);
        });
    }
    connect(ui->applyCamera, &QPushButton::clicked, this, [this] {
        CameraConfig cfg{ui->exposure->value(), ui->gain->value(), ui->fps->value()};
        if (static_cast<std::int64_t>(cfg.fps) * cfg.exposureUs > 1000000) {
            ui->message->setText("曝光时间超过单帧周期，请降低曝光或帧率");
            return;
        }
        if (runOnEngine([&] { engine.configureCamera(cfg); })) {
            editingCamera = false;
            ui->applyCamera->setEnabled(false);
            ui->resetCamera->setEnabled(false);
            ui->message->setText("相机参数已应用");
        }
    });
    connect(ui->resetCamera, &QPushButton::clicked, this, [this] {
        editingCamera = false;
        cameraLoaded = false;
        ui->message->clear();
    });
    connect(ui->acquire, &QPushButton::clicked, this, [this] {
        const bool nextOn = !latest.acquiring;
        runOnEngine([&] { engine.setAcquiring(nextOn); });
    });

    connect(ui->motorConfig, &QPushButton::clicked, this, &CaptureWindow::openMotorDialog);
    connect(ui->openMotorConfig, &QPushButton::clicked, this, &CaptureWindow::openMotorDialog);
    connect(ui->openFolder, &QPushButton::clicked, this, &CaptureWindow::openOutputFolder);
    connect(ui->returnMotorFast, &QPushButton::clicked, this, [this] {
        runOnEngine([&] { engine.returnMotorToStartFast(); });
    });

    for (auto *spin : {ui->amplitude, ui->frequency}) {
        connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
            if (latest.motorState.source == "simulator") {
                MotorConfig m{ui->amplitude->value(), ui->frequency->value()};
                runOnEngine([&] { engine.configureMotor(m); });
            }
        });
    }

    connect(ui->scanButton, &QPushButton::clicked, this, [this] {
        if (latest.scanRecording) {
            runOnEngine([&] { engine.stopScanCapture(); });
            ui->message->setText("已停止扫描，正在将内存缓冲区剩余图像写入磁盘…");
            return;
        }
        const auto cfg = readSaveConfig();
        try {
            validateSaveConfig(cfg);
        } catch (const std::exception &e) {
            ui->message->setText(QString::fromUtf8(e.what()));
            QMessageBox::warning(this, "存储配置", QString::fromUtf8(e.what()));
            return;
        }
        std::string sessionDir;
        if (runOnEngine([&] { sessionDir = engine.startScanCapture(cfg); })) {
            ui->message->setText("电机扫描已启动，高速缓存采图中…");
            ui->sessionPath->setText("当前保存目录：" + QString::fromStdString(sessionDir));
        }
    });

    connect(ui->browseDir, &QPushButton::clicked, this, [this] {
        const QString chosen = QFileDialog::getExistingDirectory(this, "选择图像保存根目录", ui->outputDir->text());
        if (!chosen.isEmpty()) {
            ui->outputDir->setText(chosen);
            engine.persistCaptureConfig(readSaveConfig());
            updateNamingPreview();
        }
    });

    auto onSaveSettingChanged = [this] {
        updateNamingPreview();
        engine.persistCaptureConfig(readSaveConfig());
    };
    connect(ui->outputDir, &QLineEdit::editingFinished, this, onSaveSettingChanged);
    connect(ui->leftPrefix, &QLineEdit::textChanged, this, onSaveSettingChanged);
    connect(ui->rightPrefix, &QLineEdit::textChanged, this, onSaveSettingChanged);
    connect(ui->createSessionFolder, &QCheckBox::toggled, this, onSaveSettingChanged);
    connect(ui->separateFolders, &QCheckBox::toggled, this, onSaveSettingChanged);
    connect(ui->startIndex, qOverload<int>(&QSpinBox::valueChanged), this, onSaveSettingChanged);
    connect(ui->zeroPadWidth, qOverload<int>(&QSpinBox::valueChanged), this, onSaveSettingChanged);
    connect(ui->formatCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, onSaveSettingChanged);
    connect(ui->maxBufferMB, qOverload<int>(&QSpinBox::valueChanged), this, onSaveSettingChanged);

    fpsClock.start();
    connect(&poll, &QTimer::timeout, this, &CaptureWindow::refresh);
    poll.start(33); // 30 Hz UI 预览与状态刷新，不干扰后台高速采图与写盘
    refresh();
}

CaptureWindow::~CaptureWindow() = default;

void CaptureWindow::closeEvent(QCloseEvent *event) {
    const auto snap = engine.snapshot(lastPreviewSeq);
    if (snap.recorder.recording || snap.recorder.flushing || snap.recorder.bufferedFrames > 0) {
        const auto choice = QMessageBox::question(
            this, "退出确认",
            QString("内存缓冲区还有 %1 帧图像正在写入磁盘。\n是否等待全部图像保存完成后再安全退出？")
                .arg(snap.recorder.bufferedFrames),
            QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Yes);
        if (choice != QMessageBox::Yes) {
            event->ignore();
            return;
        }
    }
    poll.stop();
    event->accept();
}

SaveConfig CaptureWindow::readSaveConfig() const {
    SaveConfig cfg;
    cfg.outputDir = ui->outputDir->text().trimmed().toStdString();
    cfg.createSessionFolder = ui->createSessionFolder->isChecked();
    cfg.separateFolders = ui->separateFolders->isChecked();
    cfg.leftPrefix = ui->leftPrefix->text().trimmed().toStdString();
    cfg.rightPrefix = ui->rightPrefix->text().trimmed().toStdString();
    cfg.startIndex = ui->startIndex->value();
    cfg.zeroPadWidth = ui->zeroPadWidth->value();
    const int fmtIdx = ui->formatCombo->currentIndex();
    cfg.format = fmtIdx == 1 ? SaveFormat::Bmp : fmtIdx == 2 ? SaveFormat::Pgm : SaveFormat::PngFast;
    cfg.maxBufferMB = ui->maxBufferMB->value();
    return cfg;
}

void CaptureWindow::applySaveConfigToUi(const SaveConfig &cfg) {
    QSignalBlocker a(ui->outputDir), b(ui->createSessionFolder), c(ui->separateFolders),
                   d(ui->leftPrefix), e(ui->rightPrefix), f(ui->startIndex),
                   g(ui->zeroPadWidth), h(ui->formatCombo), i(ui->maxBufferMB);
    ui->outputDir->setText(QString::fromStdString(cfg.outputDir));
    ui->createSessionFolder->setChecked(cfg.createSessionFolder);
    ui->separateFolders->setChecked(cfg.separateFolders);
    ui->leftPrefix->setText(QString::fromStdString(cfg.leftPrefix));
    ui->rightPrefix->setText(QString::fromStdString(cfg.rightPrefix));
    ui->startIndex->setValue(cfg.startIndex);
    ui->zeroPadWidth->setValue(cfg.zeroPadWidth);
    ui->formatCombo->setCurrentIndex(cfg.format == SaveFormat::Bmp ? 1 : cfg.format == SaveFormat::Pgm ? 2 : 0);
    ui->maxBufferMB->setValue(cfg.maxBufferMB);
}

void CaptureWindow::updateNamingPreview() {
    const auto cfg = readSaveConfig();
    const auto [l1, r1] = previewRelativePaths(cfg);
    SaveConfig nextCfg = cfg;
    nextCfg.startIndex = cfg.startIndex + 1;
    const auto [l2, r2] = previewRelativePaths(nextCfg);
    ui->namingPreview->setText(QString("命名示例：%1, %2  →  %3, %4")
        .arg(QString::fromStdString(l1), QString::fromStdString(r1),
             QString::fromStdString(l2), QString::fromStdString(r2)));
}

bool CaptureWindow::runOnEngine(const std::function<void()> &fn) {
    std::exception_ptr failure;
    QMetaObject::invokeMethod(&engine, [&] {
        try { fn(); } catch (...) { failure = std::current_exception(); }
    }, Qt::BlockingQueuedConnection);
    if (failure) {
        try { std::rethrow_exception(failure); }
        catch (const std::exception &e) {
            const QString msg = QString::fromUtf8(e.what());
            ui->message->setText(ui->message->fontMetrics().elidedText(msg, Qt::ElideRight, 460));
            ui->message->setToolTip(msg);
        }
        return false;
    }
    return true;
}

void CaptureWindow::openMotorDialog() {
    if (!motorDialog) motorDialog = std::make_unique<CaptureMotorDialog>(engine, this);
    motorDialog->show();
    motorDialog->raise();
    motorDialog->activateWindow();
}

void CaptureWindow::openOutputFolder() {
    QString target = QString::fromStdString(latest.recorder.activeSessionDir);
    if (target.isEmpty() || !QDir(target).exists()) target = ui->outputDir->text().trimmed();
    if (target.isEmpty()) return;
    QDir().mkpath(target);
    QDesktopServices::openUrl(QUrl::fromLocalFile(target));
}

void CaptureWindow::refresh() {
    auto snap = engine.snapshot(lastPreviewSeq);
    if (!snap.previewFrame.left.empty() && snap.previewFrame.sequence != lastPreviewSeq) {
        lastPreviewSeq = snap.previewFrame.sequence;
        ++previewFrames;
        ui->left->setFrame(snap.previewFrame, false);
        ui->right->setFrame(snap.previewFrame, true);
    }

    const auto elapsed = fpsClock.elapsed();
    if (elapsed >= 1000) {
        previewFps = previewFrames * 1000.0 / elapsed;
        previewFrames = 0;
        fpsClock.restart();
        ui->frameRates->setText(QString("采集 %1 FPS  ·  预览 %2 FPS")
            .arg(snap.captureFps, 0, 'f', 1).arg(previewFps, 0, 'f', 1));
    }

    latest = std::move(snap);
    const bool mono = !latest.previewFrame.left.empty() && latest.previewFrame.right.empty() &&
                      latest.cameraSource == "daheng";
    ui->right->setVisible(!mono);
    ui->deviceLabel->setText(latest.device.empty() ? QStringLiteral("相机未就绪") : QString::fromStdString(latest.device));
    ui->frameInfo->setText(QString("%1  ·  %2×%3  ·  #%4")
        .arg(!latest.cameraFault.empty() ? QStringLiteral("相机故障")
             : latest.acquiring ? QStringLiteral("采集中") : QStringLiteral("已暂停"))
        .arg(latest.previewFrame.width).arg(latest.previewFrame.height).arg(latest.sequence));

    if (!editingCamera && !cameraLoaded) {
        QSignalBlocker a(ui->exposure), b(ui->gain), c(ui->fps);
        ui->exposure->setValue(latest.camera.exposureUs);
        ui->gain->setValue(latest.camera.gainDb);
        ui->fps->setValue(latest.camera.fps);
        ui->applyCamera->setEnabled(false);
        ui->resetCamera->setEnabled(false);
        cameraLoaded = true;
    }

    ui->acquire->setText(latest.acquiring ? "暂停采集" : "启动采集");
    ui->acquire->setIcon(icon(latest.acquiring ? "pause" : "play", "#ffffff"));
    ui->acquire->setEnabled(latest.cameraFault.empty() && !latest.scanRecording);

    const bool rs485 = latest.motorState.source == "rs485";
    ui->rs485Summary->setVisible(rs485);
    ui->returnMotorFast->setVisible(rs485);
    for (auto *w : std::initializer_list<QWidget *>{ui->amplitudeLabel, ui->amplitude, ui->frequencyLabel, ui->frequency})
        w->setVisible(!rs485);
    ui->angle->setText(QString::number(latest.motorState.angleDeg, 'f', 2) + "°");
    if (rs485) {
        const auto &m = latest.motorState;
        const QString port = m.rs485.portName.empty() ? QStringLiteral("未选择串口") : QString::fromStdString(m.rs485.portName);
        ui->rs485Summary->setText(QString("RS485：%1（%2 · %3）\n范围：%4° → %5° · %6 °/s")
            .arg(port, m.connected ? QStringLiteral("已连接") : QStringLiteral("未连接"), stageText(m.stage))
            .arg(m.rs485.startAngleDeg, 0, 'f', 2).arg(m.rs485.endAngleDeg, 0, 'f', 2)
            .arg(m.rs485.speedDegPerSec, 0, 'f', 1));
    }

    const auto &rec = latest.recorder;
    const bool busySaving = rec.recording || rec.flushing;
    ui->scanButton->setText(latest.scanRecording ? "  停止扫描（后台继续落盘）" : "  启动扫描并采图");
    ui->scanButton->setIcon(icon(latest.scanRecording ? "pause" : "play", "#ffffff"));
    ui->scanButton->setEnabled(latest.scanRecording ||
        (latest.acquiring && latest.motorState.connected && !rec.flushing));
    ui->returnMotorFast->setEnabled(rs485 && latest.motorState.connected && !latest.scanRecording);

    // 扫描/落盘期间锁定存储命名参数，避免中途改名导致序列错乱
    for (auto *w : std::initializer_list<QWidget *>{ui->outputDir, ui->browseDir, ui->createSessionFolder,
                                                    ui->separateFolders, ui->leftPrefix, ui->rightPrefix,
                                                    ui->startIndex, ui->zeroPadWidth, ui->formatCombo, ui->maxBufferMB})
        w->setEnabled(!busySaving);

    const double bufMB = rec.bufferedBytes / (1024.0 * 1024.0);
    const double maxMB = std::max(1.0, rec.maxBufferBytes / (1024.0 * 1024.0));
    ui->writeRateLabel->setText(QString("写盘：%1 fps").arg(rec.writeFps, 0, 'f', 1));
    ui->metricsLabel->setText(
        QString("已采集：%1 帧  |  已保存：%2 帧  |  内存缓冲待写：%3 帧 (%4 / %5 MB)  |  丢帧：%6")
            .arg(rec.capturedFrames).arg(rec.savedFrames).arg(rec.bufferedFrames)
            .arg(bufMB, 0, 'f', 1).arg(maxMB, 0, 'f', 0).arg(rec.droppedFrames));

    if (rec.capturedFrames > 0) {
        ui->saveProgress->setMaximum(static_cast<int>(rec.capturedFrames));
        ui->saveProgress->setValue(static_cast<int>(std::min(rec.savedFrames, rec.capturedFrames)));
    } else {
        ui->saveProgress->setMaximum(1);
        ui->saveProgress->setValue(0);
    }

    if (rec.recording) {
        ui->recorderState->setText("扫描采图中（高速写入内存缓冲 + 后台并行落盘）");
        ui->recorderState->setStyleSheet("color:#087b71;font-weight:bold");
        wasRecordingOrFlushing = true;
    } else if (rec.flushing) {
        ui->recorderState->setText(QString("电机扫描已结束，正在把内存缓冲区剩余 %1 帧写入磁盘…").arg(rec.bufferedFrames));
        ui->recorderState->setStyleSheet("color:#b36b00;font-weight:bold");
        wasRecordingOrFlushing = true;
    } else if (wasRecordingOrFlushing && rec.capturedFrames > 0) {
        wasRecordingOrFlushing = false;
        ui->recorderState->setText(QString("全部保存完成！共保存 %1 组双目图像（丢帧 %2）")
            .arg(rec.savedFrames).arg(rec.droppedFrames));
        ui->recorderState->setStyleSheet("color:#0b7d3e;font-weight:bold");
        ui->message->setText(QString("保存完成：%1 组图像已全部落盘").arg(rec.savedFrames));
    }

    if (!rec.activeSessionDir.empty())
        ui->sessionPath->setText("当前保存目录：" + QString::fromStdString(rec.activeSessionDir));

    const std::string fault = !latest.cameraFault.empty() ? latest.cameraFault
        : !latest.motorState.fault.empty() ? latest.motorState.fault
        : rec.lastError;
    if (!fault.empty()) {
        const QString msg = QString::fromStdString(fault);
        ui->message->setText(ui->message->fontMetrics().elidedText(msg, Qt::ElideRight, 460));
        ui->message->setToolTip(msg);
    }
}

}
