#include "../ui/window.hpp"
#include "../ui/views.hpp"
#include <QApplication>
#include <QComboBox>
#include <QDialog>
#include <QDir>
#include <QFile>
#include <QLabel>
#include <QPushButton>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QTimer>
#include <QElapsedTimer>
#include <QTabBar>
#include <iostream>
#include <stdexcept>

// In-process Qt widget test against smoke.py's isolated camera and RPC service.
int main(int argc, char **argv) {
    QApplication app(argc, argv);
    app.setStyle("Fusion");
    luma::Client client("127.0.0.1", qEnvironmentVariableIntValue("LUMA_PORT"),
                        qEnvironmentVariable("LUMA_TOKEN").toStdString());
    luma::Window window(client, "Isolated calibration UI test");
    window.show();
    QElapsedTimer deadline;
    deadline.start();
    QTimer timer;
    int step = 0;
    int printed = -1;
    QDialog *dialog = nullptr;
    std::uint64_t previousPaintCount = 0;
    auto require = [](bool condition, const char *message) {
        if (!condition) throw std::runtime_error(message);
    };
    auto button = [&](const char *name) {
        auto *b = dialog->findChild<QPushButton *>(name);
        require(b != nullptr, name);
        return b;
    };
    auto screenshot = [&](const QString &name) {
        const auto path = qEnvironmentVariable("LUMA_UI_ARTIFACTS");
        if (path.isEmpty()) return;
        QDir().mkpath(path);
        require(dialog->grab().save(path + "/" + name + ".png"), "Screenshot failed");
        for (auto *b : dialog->findChildren<QPushButton *>()) {
            if (!b->isVisible()) continue;
            const QRect bounds(b->mapTo(dialog, {}), b->size());
            require(dialog->rect().contains(bounds), "Button outside dialog bounds");
            require(b->fontMetrics().horizontalAdvance(b->text()) + 16 <= b->width(),
                    "Button label clipped");
        }
    };
    auto cameraView = [&] {
        return static_cast<luma::CameraView *>(dialog->findChild<QWidget *>("left"));
    };
    auto hasImage = [&] {
        const auto image = cameraView()->grab().toImage();
        int bright = 0;
        for (int y = 0; y < image.height(); y += 4)
            for (int x = 0; x < image.width(); x += 4) {
                const auto color = image.pixelColor(x, y);
                if (color.red() > 180 && color.red() == color.green() && color.green() == color.blue())
                    ++bright;
            }
        return bright > 100;
    };
    QObject::connect(&timer, &QTimer::timeout, &window, [&] {
        try {
            if (step != printed) { std::cout << "UI step " << step << std::endl; printed = step; }
            require(deadline.elapsed() < 28000, "UI test timed out");
            if (step == 0) {
                auto *open = window.findChild<QPushButton *>("calibration");
                require(open != nullptr, "No calibration entry in main window");
                open->click();
                dialog = window.findChild<QDialog *>();
                require(dialog && dialog->isVisible(), "Calibration dialog did not open");
                ++step;
                return;
            }
            if (step == 1 && button("configure")->isEnabled()) {
                if (cameraView()->paintedFrames() < 2) return;
                require(hasImage(), "Initial live preview is blank");
                screenshot("calibration-live-initial");
                dialog->findChild<QComboBox *>("mode")->setCurrentIndex(1);
                dialog->findChild<QComboBox *>("pattern")->setCurrentIndex(0);
                dialog->findChild<QSpinBox *>("columns")->setValue(9);
                dialog->findChild<QSpinBox *>("rows")->setValue(6);
                dialog->findChild<QSpinBox *>("samples")->setValue(3);
                dialog->findChild<QDoubleSpinBox *>("spacing")->setValue(20);
                button("configure")->click();
                ++step;
                return;
            }
            const auto state = client.calibrationStatus();
            if (step < 10) require(state.error.empty(), state.error.c_str());
            if (state.busy) return;
            if (step == 2 && state.options.mode == "mono_left" && button("capture")->isEnabled()) {
                button("capture")->click(); ++step; return;
            }
            if (step == 3 && state.samples == 1 && button("remove")->isEnabled()) {
                require(!button("solve")->isEnabled() && !button("save")->isEnabled(), "Premature solve/export");
                dialog->findChild<QTabBar *>("viewTabs")->setCurrentIndex(1);
                require(hasImage(), "Captured sample preview is blank");
                screenshot("calibration-mono");
                button("remove")->click(); ++step; return;
            }
            if (step == 4 && state.samples == 0 && button("configure")->isEnabled()) {
                dialog->findChild<QTabBar *>("viewTabs")->setCurrentIndex(0);
                dialog->findChild<QComboBox *>("mode")->setCurrentIndex(0);
                button("configure")->click(); ++step; return;
            }
            if (step == 5 && state.options.mode == "stereo" && button("capture")->isEnabled()) {
                button("capture")->click(); ++step; return;
            }
            if (step == 6 && state.samples == 1 && button("remove")->isEnabled()) {
                dialog->resize(900, 650);
                ++step;
                return;
            }
            if (step == 7) {
                require(dialog->size() == QSize(900, 650), "Minimum window size grew");
                screenshot("calibration-stereo-minimum");
                QFile yaml(qEnvironmentVariable("LUMA_CALIBRATION_TEST_YAML"));
                require(yaml.open(QIODevice::ReadOnly), "No solved test YAML");
                client.importCalibration(yaml.readAll().toStdString());
                ++step;
                return;
            }
            if (step == 8 && state.hasResult && button("save")->isEnabled()) {
                require(state.samples == 0 && !button("solve")->isEnabled(), "Import should not restore samples");
                require(hasImage(), "Import cleared live preview");
                screenshot("calibration-imported");
                dialog->findChild<QComboBox *>("mode")->setCurrentIndex(1);
                dialog->findChild<QSpinBox *>("columns")->setValue(8);
                button("configure")->click();
                ++step;
                return;
            }
            if (step == 9 && state.options.columns == 8 && button("capture")->isEnabled()) {
                require(hasImage(), "Configure cleared live preview");
                button("capture")->click();
                ++step;
                return;
            }
            if (step == 10) { ++step; return; }
            if (step == 11 && !state.error.empty() && button("capture")->isEnabled()) {
                require(state.samples == 0, "Wrong board unexpectedly accepted");
                require(hasImage(), "Failed detection cleared live preview");
                previousPaintCount = cameraView()->paintedFrames();
                ++step;
                return;
            }
            if (step == 12 && cameraView()->paintedFrames() > previousPaintCount + 1) {
                screenshot("calibration-live-after-failure");
                dialog->findChild<QTabBar *>("viewTabs")->setCurrentIndex(1);
                require(dialog->findChild<QLabel *>("previewStatus")->text() == "暂无样本图像",
                        "Missing empty sample message");
                dialog->findChild<QTabBar *>("viewTabs")->setCurrentIndex(0);
                require(hasImage(), "Returning to live preview is blank");
                timer.stop();
                window.close();
                std::cout << "PASS: Qt live preview, failed detection, view switching, mono/stereo controls, capture, remove, import, minimum-size layout\n";
                app.exit(0);
            }
        } catch (const std::exception &e) {
            timer.stop();
            if (dialog) {
                screenshot("calibration-ui-failure");
                std::cerr << "status: " << dialog->findChild<QLabel *>("status")->text().toStdString() << '\n';
            }
            std::cerr << "UI test failed: " << e.what() << '\n';
            app.exit(1);
        }
    });
    timer.start(100);
    return app.exec();
}
