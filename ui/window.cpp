#include "window.hpp"
#include "calibration_dialog.hpp"
#include "handeye_dialog.hpp"
#include "motor_dialog.hpp"
#include "ui_window.h"
#include <QtConcurrent/QtConcurrentRun>
#include <QApplication>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QMessageBox>
#include <QSignalBlocker>
#include <QSettings>
#include <QUrl>
#include <utility>

namespace luma {
Window::Window(Client c, QString endpoint)
    : ui(std::make_unique<Ui::Window>()), client(std::move(c)) {
    ui->setupUi(this);
    rpcPool.setMaxThreadCount(1);
    rpcPool.setExpiryTimeout(-1);
    savePool.setMaxThreadCount(1);
    savePool.setExpiryTimeout(-1);
    QSettings settings(QApplication::applicationDirPath() + "/config/camera.ini", QSettings::IniFormat);
    const int width = settings.value("preview/maxWidth", 320).toInt();
    if (width == 0 || (width >= 160 && width <= 1920)) previewMaxWidth = width;
    ui->endpoint->setText(endpoint);
    setWindowIcon(icon("scan-line", "#078c81", 32));
    ui->logo->setPixmap(icon("scan-line", "#6ce0c8", 30).pixmap(30, 30));
    ui->previewIcon->setPixmap(icon("camera").pixmap(18, 18));
    ui->cameraIcon->setPixmap(icon("camera").pixmap(18, 18));
    ui->cloudIcon->setPixmap(icon("box").pixmap(18, 18));
    ui->motorIcon->setPixmap(icon("move-horizontal").pixmap(18, 18));
    ui->algorithmIcon->setPixmap(icon("scan-line").pixmap(18, 18));
    ui->activityIcon->setPixmap(icon("activity").pixmap(18, 18));
    ui->manual->setIcon(icon("book-open", "#d6eae9"));
    ui->calibration->setIcon(icon("camera", "#d6eae9"));
    ui->handEye->setIcon(icon("scan-line", "#d6eae9"));
    ui->motorConfig->setIcon(icon("move-horizontal", "#d6eae9"));
    auto openMotorDialog = [this] {
        if (!motorDialog) motorDialog = std::make_unique<MotorDialog>(client, this);
        motorDialog->show();
        motorDialog->raise();
        motorDialog->activateWindow();
    };
    connect(ui->motorConfig, &QPushButton::clicked, this, openMotorDialog);
    connect(ui->openMotorConfig, &QPushButton::clicked, this, openMotorDialog);
    connect(ui->returnMotorFast, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.returnMotorToStartFast(); });
    });
    connect(ui->calibration, &QPushButton::clicked, this, [this] {
        if (!calibrationDialog) calibrationDialog = std::make_unique<CalibrationDialog>(client, this);
        calibrationDialog->show();
        calibrationDialog->raise();
        calibrationDialog->activateWindow();
    });
    connect(ui->handEye, &QPushButton::clicked, this, [this] {
        if (!handEyeDialog) handEyeDialog = std::make_unique<HandEyeDialog>(client, this);
        handEyeDialog->show();
        handEyeDialog->raise();
        handEyeDialog->activateWindow();
    });
    ui->applyCamera->setIcon(icon("check"));
    ui->applyMotor->setIcon(icon("check"));
    ui->applyAlgorithm->setIcon(icon("check", "#ffffff"));
    ui->resetCamera->setIcon(icon("rotate-ccw"));
    ui->resetMotor->setIcon(icon("rotate-ccw"));
    ui->resetAlgorithm->setIcon(icon("rotate-ccw"));
    ui->resetCloudView->setIcon(icon("rotate-ccw"));
    for (int k : {1, 3, 5, 7, 9, 11, 15, 21, 31})
        ui->gaussianKernel->addItem(k == 1 ? QStringLiteral("1（关闭）") : QString("%1 × %1").arg(k), k);
    connect(ui->algorithmCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { editAlgorithm(); });
    connect(ui->gaussianKernel, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { editAlgorithm(); });
    connect(ui->grayThreshold, qOverload<int>(&QSpinBox::valueChanged), this, [this] { editAlgorithm(); });
    connect(ui->minBrightPixels, qOverload<int>(&QSpinBox::valueChanged), this, [this] { editAlgorithm(); });
    connect(ui->applyAlgorithm, &QPushButton::clicked, this, [this] {
        CenterlineConfig cfg;
        cfg.algorithm = ui->algorithmCombo->currentData().toString().toStdString();
        if (cfg.algorithm.empty()) cfg.algorithm = "intensity_centroid";
        cfg.grayThreshold = ui->grayThreshold->value();
        cfg.gaussianKernelSize = ui->gaussianKernel->currentData().toInt();
        if (cfg.gaussianKernelSize < 1) cfg.gaussianKernelSize = 1;
        cfg.minimumBrightPixels = ui->minBrightPixels->value();
        request([cfg](const Client &c) { c.configureCenterline(cfg); });
    });
    connect(ui->resetAlgorithm, &QPushButton::clicked, this, [this] {
        editingAlgorithm = false;
        ui->message->clear();
    });
    connect(ui->loadCalibration, &QPushButton::clicked, this, &Window::importCalibrationForReconstruction);
    connect(ui->resetCloudView, &QPushButton::clicked, this, [this] { ui->cloud->resetView(); });
    connect(ui->clearCloud, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.clearPointCloud(); });
    });
    connect(ui->saveCloud, &QPushButton::clicked, this, &Window::savePointCloudFile);
    connect(&saveWatcher, &QFutureWatcher<QString>::finished, this, [this] {
        const QString result = saveWatcher.result();
        ui->saveCloud->setEnabled(state.reconstruction.totalPoints > 0);
        if (result.startsWith("ERR:")) {
            const QString err = result.mid(4);
            ui->message->setText(ui->message->fontMetrics().elidedText(err, Qt::ElideRight, 450));
            ui->message->setToolTip(err);
            QMessageBox::warning(this, "保存点云", err);
        } else if (!result.isEmpty()) {
            ui->message->setText(result);
            ui->message->setToolTip(result);
        }
    });

    connect(ui->manual, &QPushButton::clicked, this, [this] {
        QDir dir(QApplication::applicationDirPath());
        do {
            const auto path = dir.filePath("docs/learning/index.html");
            if (QFileInfo::exists(path) && QDesktopServices::openUrl(QUrl::fromLocalFile(path))) return;
        } while (dir.cdUp());
        ui->message->setText("找不到 docs/learning/index.html");
    });
    for (auto *field : {ui->exposure, ui->gain, ui->fps})
        connect(field, qOverload<int>(&QSpinBox::valueChanged), this, [this] { edit(true); });
    for (auto *field : {ui->amplitude, ui->frequency})
        connect(field, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { edit(false); });
    connect(ui->acquire, &QPushButton::clicked, this, [this] {
        request([on = !state.acquiring](const Client &c) { c.setAcquiring(on); });
    });
    connect(ui->sweep, &QPushButton::clicked, this, [this] {
        if (state.motorState.source == "rs485") {
            request([running = state.motorState.running](const Client &c) {
                if (running) c.stopMotor();
                else c.startMotorScan();
            });
            return;
        }
        request([on = !state.sweeping](const Client &c) { c.setSweeping(on); });
    });
    connect(ui->applyCamera, &QPushButton::clicked, this, [this] {
        CameraConfig cfg{ui->exposure->value(), ui->gain->value(), ui->fps->value()};
        if (cfg.fps * cfg.exposureUs > 1000000) {
            ui->message->setText("曝光时间超过帧周期，请降低曝光或帧率");
            return;
        }
        request([cfg](const Client &c) { c.configureCamera(cfg); });
    });
    connect(ui->applyMotor, &QPushButton::clicked, this, [this] {
        MotorConfig cfg{ui->amplitude->value(), ui->frequency->value()};
        request([cfg](const Client &c) { c.configureMotor(cfg); });
    });
    connect(ui->resetCamera, &QPushButton::clicked, this, [this] { editingCamera = false; ui->message->clear(); });
    connect(ui->resetMotor, &QPushButton::clicked, this, [this] { editingMotor = false; ui->message->clear(); });
    connect(&watcher, &QFutureWatcher<Result>::finished, this, [this] {
        auto result = watcher.result();
        rpcMs = requestClock.nsecsElapsed() / 1000000.;
        busy = false;
        // Fetch the next snapshot while the GUI prepares and paints this one.
        if (result.error.isEmpty() && result.preview.status.acquiring &&
            result.preview.status.camera.fps >= 60 && !queued)
            request();
        if (!result.error.isEmpty()) {
            ui->message->setText(ui->message->fontMetrics().elidedText(result.error, Qt::ElideRight, 450));
            ui->message->setToolTip(result.error);
            ui->connection->setText("请求异常");
            ui->connection->setStyleSheet("color:#ffbd88");
        } else {
            if (result.hasAlgorithms) populateAlgorithms(result.algorithms);
            display(std::move(result.preview));
        }
        if (busy) return;
        if (queued) request(std::exchange(queued, {}));
        else {
            // Pace from request start; a slow request must not add another full interval.
            const int period = state.acquiring && result.error.isEmpty()
                ? (state.camera.fps >= 60 ? 0 : qRound(1000. / state.camera.fps)) : 100;
            poll.start(qMax(0, period - int(requestClock.elapsed())));
        }
    });
    connect(&poll, &QTimer::timeout, this, [this] { request(); });
    poll.setSingleShot(true);
    poll.setTimerType(Qt::PreciseTimer);
    metricsClock.start();
    request();
}

Window::~Window() {
    rpcPool.waitForDone();
    savePool.waitForDone();
}

void Window::importCalibrationForReconstruction() {
    QSettings saved("LumaLineSensorRpc", "Calibration");
    const auto path = QFileDialog::getOpenFileName(this, "导入双目标定参数",
        saved.value("file").toString(), "OpenCV YAML (*.yml *.yaml)");
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly) || file.size() > 128 * 1024) {
        QMessageBox::warning(this, "导入标定", "文件不可读或超过 128 KiB");
        return;
    }
    const auto yaml = file.readAll().toStdString();
    saved.setValue("file", path);
    request([yaml](const Client &c) { c.loadReconstructionCalibration(yaml); });
}

void Window::savePointCloudFile() {
    if (state.reconstruction.totalPoints == 0 || saveWatcher.isRunning()) return;
    QSettings saved("LumaLineSensorRpc", "PointCloud");
    QString selectedFilter;
    auto path = QFileDialog::getSaveFileName(
        this, "保存点云", saved.value("file", "scan_cloud.pcd").toString(),
        "二进制 PCD (*.pcd);;ASCII PCD (*.pcd);;ASCII PLY (*.ply)", &selectedFilter);
    if (path.isEmpty()) return;
    PointCloudFormat format = PointCloudFormat::PcdBinary;
    if (selectedFilter.contains("PLY", Qt::CaseInsensitive) || path.endsWith(".ply", Qt::CaseInsensitive)) {
        format = PointCloudFormat::PlyAscii;
        if (!path.endsWith(".ply", Qt::CaseInsensitive)) path += ".ply";
    } else {
        format = selectedFilter.contains("ASCII", Qt::CaseInsensitive)
            ? PointCloudFormat::PcdAscii : PointCloudFormat::PcdBinary;
        if (!path.endsWith(".pcd", Qt::CaseInsensitive)) path += ".pcd";
    }
    saved.setValue("file", path);
    ui->saveCloud->setEnabled(false);
    ui->message->setText("正在拉取完整点云并保存…");
    saveWatcher.setFuture(QtConcurrent::run(&savePool, [c = client, path, format] {
        try {
            const Cloud cloud = c.fullPointCloud();
            savePointCloud(cloud, path.toStdString(), format);
            return QString("已保存 %1 个点到 %2").arg(cloud.size()).arg(QFileInfo(path).fileName());
        } catch (const std::exception &e) {
            return QString("ERR:") + QString::fromUtf8(e.what());
        }
    }));
}

void Window::edit(bool camera) {
    (camera ? editingCamera : editingMotor) = true;
    (camera ? ui->applyCamera : ui->applyMotor)->setEnabled(true);
    (camera ? ui->resetCamera : ui->resetMotor)->setEnabled(true);
}

void Window::editAlgorithm() {
    editingAlgorithm = true;
    ui->applyAlgorithm->setEnabled(true);
    ui->resetAlgorithm->setEnabled(true);
}

void Window::populateAlgorithms(const std::vector<CenterlineAlgorithmInfo> &algorithms) {
    availableAlgorithms = algorithms;
    algorithmsLoaded = true;
    const QSignalBlocker blocker(ui->algorithmCombo);
    const QString prev = ui->algorithmCombo->currentData().toString();
    ui->algorithmCombo->clear();
    for (const auto &a : algorithms) {
        const QString name = QString::fromStdString(a.name);
        const QString label = a.displayName.empty() ? name : QString::fromStdString(a.displayName);
        ui->algorithmCombo->addItem(label, name);
    }
    const int idx = ui->algorithmCombo->findData(prev);
    if (idx >= 0) ui->algorithmCombo->setCurrentIndex(idx);
}

QString Window::algorithmDisplayName(const std::string &name) const {
    for (const auto &a : availableAlgorithms) {
        if (a.name == name)
            return a.displayName.empty() ? QString::fromStdString(a.name) : QString::fromStdString(a.displayName);
    }
    return QString::fromStdString(name);
}

void Window::request(Command command) {
    if (command) {
        ui->message->clear();
        ui->message->setToolTip({});
        ui->panel->setEnabled(false);
    }
    if (busy) {
        if (command) queued = std::move(command);
        return;
    }
    busy = true;
    poll.stop();
    requestClock.start();
    watcher.setFuture(QtConcurrent::run(&rpcPool, [c = client, command, width = previewMaxWidth,
                                                   needAlgos = !algorithmsLoaded] {
        try {
            if (command) command(c);
            Result out;
            out.preview = width == 0 ? c.preview() : c.preview(width);
            if (needAlgos) {
                out.algorithms = c.listCenterlineAlgorithms();
                out.hasAlgorithms = true;
            }
            return out;
        } catch (const std::exception &e) {
            auto reason = QString::fromUtf8(e.what());
            reason.remove("-32603: internal server error: ");
            return Result{{}, {}, false, reason};
        }
    }));
}

void Window::display(Preview p) {
    const bool stateChanged = state.acquiring != p.status.acquiring ||
        state.sweeping != p.status.sweeping || state.fault != p.status.fault ||
        state.algorithmReady != p.status.algorithmReady ||
        state.motorState.source != p.status.motorState.source ||
        state.motorState.connected != p.status.motorState.connected ||
        state.motorState.stage != p.status.motorState.stage ||
        state.motorState.fault != p.status.motorState.fault ||
        state.reconstruction.active != p.status.reconstruction.active ||
        state.reconstruction.processing != p.status.reconstruction.processing ||
        state.reconstruction.revision != p.status.reconstruction.revision ||
        state.reconstruction.centerline.algorithm != p.status.reconstruction.centerline.algorithm ||
        state.reconstruction.centerline.grayThreshold != p.status.reconstruction.centerline.grayThreshold ||
        state.reconstruction.centerline.gaussianKernelSize != p.status.reconstruction.centerline.gaussianKernelSize ||
        state.reconstruction.centerline.minimumBrightPixels != p.status.reconstruction.centerline.minimumBrightPixels ||
        state.reconstruction.error != p.status.reconstruction.error;
    if (state.cameraSource != p.status.cameraSource || (!state.fault.empty() && p.status.fault.empty()) ||
        (!state.motorState.fault.empty() && p.status.motorState.fault.empty())) {
        ui->message->clear();
        ui->message->setToolTip({});
    }
    state = p.status;
    if (!p.frame.left.empty() && p.frame.sequence != lastSequence) {
        lastSequence = p.frame.sequence;
        ++previewCount;
    }
    const auto metricsElapsed = metricsClock.elapsed();
    if (metricsElapsed >= 1000) {
        previewFps = previewCount * 1000. / metricsElapsed;
        const auto painted = ui->left->paintedFrames();
        paintFps = (painted - lastPaintCount) * 1000. / metricsElapsed;
        lastPaintCount = painted;
        previewCount = 0;
        metricsClock.restart();
        frameRates = QString("采集 %1 / 预览 %2 / 绘制 %3 FPS · RPC %4 ms")
            .arg(state.captureFps, 0, 'f', 1).arg(previewFps, 0, 'f', 1)
            .arg(paintFps, 0, 'f', 1).arg(rpcMs, 0, 'f', 1);
        ui->frameRates->setText(frameRates);
        const auto metricsPath = qEnvironmentVariable("LUMA_METRICS_FILE");
        if (!metricsPath.isEmpty()) {
            QFile log(metricsPath);
            if (log.open(QIODevice::WriteOnly | QIODevice::Append))
                log.write(QString("capture=%1 preview=%2 paint=%3 rpcMs=%4\n")
                    .arg(state.captureFps).arg(previewFps).arg(paintFps).arg(rpcMs).toUtf8());
        }
    }
    ui->left->setFrame(p.frame, false);
    ui->right->setFrame(p.frame, true);
    if (!hasCloudRevision || lastCloudRevision != p.status.reconstruction.revision ||
        (!p.cloud.empty() && p.status.reconstruction.totalPoints == 0)) {
        hasCloudRevision = true;
        lastCloudRevision = p.status.reconstruction.revision;
        ui->cloud->setCloud(std::move(p.cloud), state.algorithmReady);
    }
    if (panelClock.isValid() && panelClock.elapsed() < 200 && !stateChanged && ui->panel->isEnabled())
        return;
    panelClock.start();
    ui->connection->setText("RPC 在线");
    if (!ui->connection->styleSheet().isEmpty()) ui->connection->setStyleSheet({});
    const bool real = state.cameraSource == "daheng";
    const bool mono = real && !p.frame.left.empty() && p.frame.right.empty();
    const auto device = QString::fromStdString(state.device);
    ui->source->setToolTip(device);
    ui->source->setText(real ? ui->source->fontMetrics().elidedText(device, Qt::ElideRight, 300)
                             : state.cameraSource == "simulator" ? "模拟设备    /    " + device : QStringLiteral("相机未配置"));
    const bool rs485Motor = state.motorState.source == "rs485";
    ui->previewTitle->setText(mono ? "单目预览" : "双目预览");
    ui->right->setVisible(!mono);
    ui->fpsLabel->setText(real ? "取帧频率" : "采集帧率");
    ui->motorTitle->setText(rs485Motor ? "RS485 扫描电机" : real ? "振镜电机（模拟）" : "振镜电机");
    for (auto *w : std::initializer_list<QWidget *>{ui->amplitudeLabel, ui->amplitude, ui->frequencyLabel,
                                                    ui->frequency, ui->applyMotor, ui->resetMotor})
        w->setVisible(!rs485Motor);
    ui->rs485Summary->setVisible(rs485Motor);
    ui->returnMotorFast->setVisible(rs485Motor);
    ui->openMotorConfig->setVisible(rs485Motor);
    if (rs485Motor) {
        const auto &m = state.motorState;
        const QString port = m.rs485.portName.empty()
            ? QStringLiteral("未选择串口") : QString::fromStdString(m.rs485.portName);
        const QString conn = m.connected ? QStringLiteral("已连接") : QStringLiteral("未连接");
        const QString stage = m.stage == "outward" ? QStringLiteral("扫描去程")
            : m.stage == "returning" ? QStringLiteral("高速回程")
            : m.stage == "move" ? QStringLiteral("单点定位") : QStringLiteral("空闲");
        ui->rs485Summary->setText(QString("串口：%1（%2 · %3）\n范围：%4° → %5° · %6 °/s")
            .arg(port, conn, stage)
            .arg(m.rs485.startAngleDeg, 0, 'f', 2)
            .arg(m.rs485.endAngleDeg, 0, 'f', 2)
            .arg(m.rs485.speedDegPerSec, 0, 'f', 1));
    }
    const std::string activeFault = !state.fault.empty() ? state.fault
        : !state.motorState.fault.empty() ? state.motorState.fault
        : state.reconstruction.error;
    if (!activeFault.empty()) {
        auto reason = QString::fromStdString(activeFault);
        ui->message->setText(ui->message->fontMetrics().elidedText(reason, Qt::ElideRight, 450));
        ui->message->setToolTip(reason);
    }
    if (!queued && !ui->panel->isEnabled()) {
        ui->panel->setEnabled(true);
        if (editingCamera && state.camera.exposureUs == ui->exposure->value() &&
            state.camera.gainDb == ui->gain->value() && state.camera.fps == ui->fps->value()) editingCamera = false;
        if (editingMotor && state.motor.amplitudeDeg == ui->amplitude->value() &&
            state.motor.frequencyHz == ui->frequency->value()) editingMotor = false;
        const auto &cl = state.reconstruction.centerline;
        if (editingAlgorithm &&
            cl.algorithm == ui->algorithmCombo->currentData().toString().toStdString() &&
            cl.grayThreshold == ui->grayThreshold->value() &&
            cl.gaussianKernelSize == ui->gaussianKernel->currentData().toInt() &&
            cl.minimumBrightPixels == ui->minBrightPixels->value())
            editingAlgorithm = false;
    }
    if (!editingCamera) {
        QSignalBlocker a(ui->exposure), b(ui->gain), c(ui->fps);
        ui->exposure->setValue(state.camera.exposureUs);
        ui->gain->setValue(state.camera.gainDb);
        ui->fps->setValue(state.camera.fps);
        ui->applyCamera->setEnabled(false);
        ui->resetCamera->setEnabled(false);
    }
    if (!editingMotor) {
        QSignalBlocker a(ui->amplitude), b(ui->frequency);
        ui->amplitude->setValue(state.motor.amplitudeDeg);
        ui->frequency->setValue(state.motor.frequencyHz);
        ui->applyMotor->setEnabled(false);
        ui->resetMotor->setEnabled(false);
    }
    if (!editingAlgorithm) {
        const auto &cl = state.reconstruction.centerline;
        QSignalBlocker a(ui->algorithmCombo), b(ui->grayThreshold), c(ui->gaussianKernel), d(ui->minBrightPixels);
        const QString algoName = QString::fromStdString(cl.algorithm);
        int algoIdx = ui->algorithmCombo->findData(algoName);
        if (algoIdx < 0 && !algoName.isEmpty()) {
            ui->algorithmCombo->addItem(algoName, algoName);
            algoIdx = ui->algorithmCombo->count() - 1;
        }
        if (algoIdx >= 0) ui->algorithmCombo->setCurrentIndex(algoIdx);
        ui->grayThreshold->setValue(cl.grayThreshold);
        int kIdx = ui->gaussianKernel->findData(cl.gaussianKernelSize);
        if (kIdx < 0) {
            ui->gaussianKernel->addItem(QString("%1 × %1").arg(cl.gaussianKernelSize), cl.gaussianKernelSize);
            kIdx = ui->gaussianKernel->count() - 1;
        }
        ui->gaussianKernel->setCurrentIndex(kIdx);
        ui->minBrightPixels->setValue(cl.minimumBrightPixels);
        ui->applyAlgorithm->setEnabled(false);
        ui->resetAlgorithm->setEnabled(false);
    }
    auto toggle = [](QPushButton *button, bool on, QString name) {
        auto text = (on ? "暂停" : "启动") + name;
        if (button->text() != text) {
            button->setText(text);
            button->setIcon(icon(on ? "pause" : "play", "#ffffff"));
        }
        button->setEnabled(true);
    };
    toggle(ui->acquire, state.acquiring, "采集");
    if (rs485Motor) {
        const bool running = state.motorState.running;
        const QString text = running ? QStringLiteral("停止电机") : QStringLiteral("启动扫描");
        if (ui->sweep->text() != text) {
            ui->sweep->setText(text);
            ui->sweep->setIcon(icon(running ? "pause" : "play", "#ffffff"));
        }
        ui->sweep->setEnabled(state.motorState.connected);
        ui->returnMotorFast->setEnabled(state.motorState.connected);
    } else {
        toggle(ui->sweep, state.sweeping, "摆动");
    }
    ui->angle->setText(QString::number(state.angleDeg, 'f', 2) + "°");
    ui->frameInfo->setText(QString("%1    /    %2 × %3    /    Gray8    /    #%4")
        .arg(!state.fault.empty() ? "相机故障" : state.acquiring ? "采集中" : "已暂停").arg(p.frame.width).arg(p.frame.height).arg(p.frame.sequence));
    const auto &rec = state.reconstruction;
    const QString algoLabel = algorithmDisplayName(rec.centerline.algorithm);
    if (!rec.calibrationLoaded) {
        ui->cloudInfo->setText(QString("未加载双目标定 · %1").arg(algoLabel));
    } else if (rec.active || rec.processing) {
        ui->cloudInfo->setText(QString("%1 点 · %2 帧 · %3 · 重建中")
            .arg(rec.totalPoints).arg(rec.processedFrames).arg(algoLabel));
    } else if (rec.totalPoints > 0) {
        ui->cloudInfo->setText(QString("%1 点 · %2 帧 · %3 · 基线 %4 mm")
            .arg(rec.totalPoints).arg(rec.processedFrames).arg(algoLabel).arg(rec.baselineMm, 0, 'f', 1));
    } else {
        ui->cloudInfo->setText(QString("已就绪 · %1 · 基线 %2 mm")
            .arg(algoLabel).arg(rec.baselineMm, 0, 'f', 1));
    }
    ui->saveCloud->setEnabled(rec.totalPoints > 0 && !saveWatcher.isRunning());
    ui->clearCloud->setEnabled(rec.totalPoints > 0 || rec.processedFrames > 0);
}
}
