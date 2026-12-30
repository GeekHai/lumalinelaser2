#pragma once
#include <LumaSensor.hpp>
#include <QDialog>
#include <QFutureWatcher>
#include <QThreadPool>
#include <QTimer>
#include <functional>
#include <memory>

namespace Ui { class HandEyeDialog; }

namespace luma {

class HandEyeDialog final : public QDialog {
public:
    explicit HandEyeDialog(Client client, QWidget *parent = nullptr);
    ~HandEyeDialog() override;

protected:
    void showEvent(QShowEvent *event) override;
    void hideEvent(QHideEvent *event) override;

private:
    using Command = std::function<void(const Client &)>;
    struct Reply {
        HandEyeState state;
        Preview annotatedPreview;
        Preview livePreview;
        bool hasLivePreview = false;
        bool imageChanged = false;
        QString error;
    };

    RobotConfig robotConfig() const;
    HandEyeOptions handEyeOptions() const;
    void request(Command command = {});
    void display(const Reply &reply);
    void displayImage();
    void updateTables();
    void updateResultAndVerify();
    void updateActions(bool available);
    void importCameraYaml();
    void importHandEyeYaml();
    void exportHandEyeYaml();

    std::unique_ptr<Ui::HandEyeDialog> ui;
    Client client;
    QTimer poll;
    QFutureWatcher<Reply> watcher;
    QThreadPool rpcPool;
    HandEyeState state;
    Preview livePreview, samplePreview;
    Command queued;
    std::uint64_t revision = 0;
    bool busy = false;
    bool first = true;
    bool editingRobot = false;
    bool editingOptions = false;
};

} // namespace luma
