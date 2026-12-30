#include "calibration_dialog.hpp"
#include "ui_calibration_dialog.h"
#include <QtConcurrent/QtConcurrentRun>
#include <QFileDialog>
#include <QFile>
#include <QSaveFile>
#include <QSettings>
#include <QShowEvent>
#include <QHideEvent>
#include <QMessageBox>
#include <QStringList>
#include <utility>

namespace luma {
namespace {
const QStringList modes{"stereo", "mono_left", "mono_right"};
const QStringList patterns{"chessboard", "symmetric_circles", "asymmetric_circles"};
}

CalibrationDialog::CalibrationDialog(Client c, QWidget *parent)
    : QDialog(parent), ui(std::make_unique<Ui::CalibrationDialog>()), client(std::move(c)) {
    ui->setupUi(this);
    ui->viewTabs->addTab("实时画面");
    ui->viewTabs->addTab("样本 / 校正");
    connect(ui->viewTabs, &QTabBar::currentChanged, this, [this] {
        poll.setInterval(ui->viewTabs->currentIndex() == 0 ? 50 : 200);
        displayImage();
        request();
    });
    rpcPool.setMaxThreadCount(1);
    rpcPool.setExpiryTimeout(-1);
    ui->capture->setIcon(icon("camera"));
    ui->remove->setIcon(icon("rotate-ccw"));
    ui->configure->setIcon(icon("check"));
    ui->load->setIcon(icon("book-open"));
    connect(ui->configure, &QPushButton::clicked, this, [this] {
        request([o = options()](const Client &c) { c.configureCalibration(o); });
    });
    connect(ui->capture, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.captureCalibration(); });
    });
    connect(ui->remove, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.removeCalibrationSample(); });
    });
    connect(ui->clear, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.clearCalibration(); });
    });
    connect(ui->solve, &QPushButton::clicked, this, [this] {
        request([](const Client &c) { c.runCalibration(); });
    });
    connect(ui->load, &QPushButton::clicked, this, &CalibrationDialog::importFile);
    connect(ui->save, &QPushButton::clicked, this, &CalibrationDialog::exportFile);
    connect(ui->close, &QPushButton::clicked, this, &QDialog::accept);
    connect(&poll, &QTimer::timeout, this, [this] { request(); });
    connect(&watcher, &QFutureWatcher<Reply>::finished, this, [this] {
        busy = false;
        const auto reply = watcher.result();
        if (!reply.error.isEmpty()) {
            ui->status->setText(reply.error);
            updateActions(false);
        } else display(reply);
        if (queued) request(std::exchange(queued, {}));
    });
    updateActions(false);
}
CalibrationDialog::~CalibrationDialog() { rpcPool.waitForDone(); }

void CalibrationDialog::showEvent(QShowEvent *e) {
    QDialog::showEvent(e);
    poll.start(ui->viewTabs->currentIndex() == 0 ? 50 : 200);
    request();
}
void CalibrationDialog::hideEvent(QHideEvent *e) {
    poll.stop();
    QDialog::hideEvent(e);
}
CalibrationOptions CalibrationDialog::options() const {
    CalibrationOptions o;
    o.mode = modes.at(ui->mode->currentIndex()).toStdString();
    o.pattern = patterns.at(ui->pattern->currentIndex()).toStdString();
    o.columns = ui->columns->value(); o.rows = ui->rows->value();
    o.spacingMm = ui->spacing->value(); o.requiredSamples = ui->samples->value();
    return o;
}
void CalibrationDialog::request(Command command) {
    if (busy) {
        if (command) {
            queued = std::move(command);
            updateActions(false);
        }
        return;
    }
    busy = true;
    if (command) updateActions(false);
    watcher.setFuture(QtConcurrent::run(&rpcPool, [c = client, command, seen = revision, initial = first,
                                                 live = ui->viewTabs->currentIndex() == 0] {
        Reply reply;
        try {
            if (command) command(c);
            reply.state = c.calibrationStatus();
            if (!reply.state.busy && (initial || seen != reply.state.revision)) {
                reply.preview = c.calibrationPreview();
                reply.imageChanged = true;
            }
            if (live) {
                reply.livePreview = c.preview(640);
                reply.hasLivePreview = true;
            }
        } catch (const std::exception &e) { reply.error = QString::fromUtf8(e.what()); }
        return reply;
    }));
}
void CalibrationDialog::display(const Reply &reply) {
    state = reply.state;
    const bool changed = first || revision != state.revision;
    if (changed && !state.busy && (first || state.operation == "configure" || state.operation == "import")) {
        ui->mode->setCurrentIndex(qMax(0, modes.indexOf(QString::fromStdString(state.options.mode))));
        ui->pattern->setCurrentIndex(qMax(0, patterns.indexOf(QString::fromStdString(state.options.pattern))));
        ui->columns->setValue(state.options.columns); ui->rows->setValue(state.options.rows);
        ui->spacing->setValue(state.options.spacingMm); ui->samples->setValue(state.options.requiredSamples);
    }
    if (!state.busy) { revision = state.revision; first = false; }
    QString message = QString("有效样本 %1 / %2 · %3")
        .arg(state.samples).arg(state.options.requiredSamples)
        .arg(state.busy ? "后台处理中：" + QString::fromStdString(state.operation)
                       : QString::fromStdString(state.error.empty() ? state.message : state.error));
    ui->status->setText(message);
    if (reply.imageChanged) {
        samplePreview = reply.preview;
    }
    if (reply.hasLivePreview) livePreview = reply.livePreview;
    displayImage();
    if (changed && !state.busy) {
        if (state.hasResult) {
            const auto &r = state.result;
            QString summary = QString("模式 %1 · %2 × %3 · %4 组\n")
                .arg(QString::fromStdString(state.options.mode)).arg(r.width).arg(r.height).arg(r.samples);
            if (state.options.mode != "mono_right")
                summary += QString("左目 RMS：%1 px\n").arg(r.leftRms, 0, 'f', 5);
            if (state.options.mode != "mono_left")
                summary += QString("右目 RMS：%1 px\n").arg(r.rightRms, 0, 'f', 5);
            if (state.options.mode == "stereo")
                summary += QString("双目 RMS：%1 px · 基线：%2 mm\n").arg(r.stereoRms, 0, 'f', 5).arg(r.baselineMm, 0, 'f', 4);
            summary += QString("K、D 和校正参数已生成，可导出 YAML。%1")
                .arg(state.operation == "import" ? "\n历史文件不包含采样图像，当前有效样本为 0。" : "");
            ui->result->setPlainText(summary);
        } else ui->result->clear();
    }
    updateActions(!state.busy);
}
void CalibrationDialog::displayImage() {
    const int view = ui->viewTabs->currentIndex();
    const bool live = view == 0;
    const bool stereo = state.options.mode == "stereo";
    const bool rightOnly = live && state.options.mode == "mono_right";
    // Live frames and calibration revisions have independent sequence numbers.
    if (displayedView != view || displayedMode != state.options.mode) {
        ui->left->setFrame({}, false);
        ui->right->setFrame({}, true);
        displayedView = view;
        displayedMode = state.options.mode;
    }
    auto frame = live ? livePreview.frame : samplePreview.frame;
    QString message;
    if (live) {
        if (!livePreview.status.fault.empty()) {
            message = "相机异常 · " + QString::fromStdString(livePreview.status.fault);
            frame = {};
        } else if (!livePreview.status.acquiring) {
            message = "相机未采集";
            frame = {};
        } else if ((rightOnly ? frame.right : frame.left).empty()) {
            message = rightOnly ? "等待右相机图像" : "等待相机图像";
        } else if (stereo && frame.right.empty()) {
            message = "实时画面 · 右相机无图像";
        } else {
            message = rightOnly ? "实时画面 · 右相机" : stereo ? "实时画面 · 左右相机" : "实时画面 · 左相机";
        }
    } else {
        message = frame.left.empty() ? "暂无样本图像" :
            state.hasResult ? "校正结果" : "最近一次有效样本";
    }
    ui->previewStatus->setText(message);
    ui->left->setFrame(frame, rightOnly);
    ui->right->setFrame(frame, true);
    ui->right->setVisible(stereo);
}
void CalibrationDialog::updateActions(bool available) {
    for (auto *button : {ui->configure, ui->capture, ui->clear, ui->load})
        button->setEnabled(available);
    ui->remove->setEnabled(available && state.samples > 0);
    ui->capture->setEnabled(available && state.samples < state.options.requiredSamples);
    ui->solve->setEnabled(available && state.samples >= state.options.requiredSamples);
    ui->save->setEnabled(available && state.hasResult);
    for (auto *control : std::initializer_list<QWidget *>{ui->mode, ui->pattern, ui->columns,
                          ui->rows, ui->spacing, ui->samples})
        control->setEnabled(available);
}
void CalibrationDialog::importFile() {
    QSettings saved("LumaLineSensorRpc", "Calibration");
    const auto path = QFileDialog::getOpenFileName(this, "导入标定参数",
        saved.value("file").toString(), "OpenCV YAML (*.yml *.yaml)");
    if (path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly) || file.size() > 128 * 1024) {
        QMessageBox::warning(this, "标定", "文件不可读或超过 128 KiB"); return;
    }
    const auto text = file.readAll().toStdString();
    saved.setValue("file", path);
    request([text](const Client &c) { c.importCalibration(text); });
}
void CalibrationDialog::exportFile() {
    if (!state.hasResult) return;
    QSettings saved("LumaLineSensorRpc", "Calibration");
    auto path = QFileDialog::getSaveFileName(this, "导出标定参数",
        saved.value("file", "camera_calibration.yml").toString(), "OpenCV YAML (*.yml *.yaml)");
    if (path.isEmpty()) return;
    if (!path.endsWith(".yml", Qt::CaseInsensitive) && !path.endsWith(".yaml", Qt::CaseInsensitive))
        path += ".yml";
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly) ||
        file.write(state.result.yaml.data(), qint64(state.result.yaml.size())) != qint64(state.result.yaml.size()) ||
        !file.commit()) {
        QMessageBox::warning(this, "标定", "无法保存文件：" + file.errorString()); return;
    }
    saved.setValue("file", path);
    ui->status->setText("已导出：" + path);
}
}
