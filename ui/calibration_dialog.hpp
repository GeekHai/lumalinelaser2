#pragma once
#include <LumaSensor.hpp>
#include <QDialog>
#include <QFutureWatcher>
#include <QTimer>
#include <QThreadPool>
#include <functional>
#include <memory>

namespace Ui { class CalibrationDialog; }
namespace luma {
class CalibrationDialog final : public QDialog {
public:
    explicit CalibrationDialog(Client client, QWidget *parent = nullptr);
    ~CalibrationDialog() override;
protected:
    void showEvent(QShowEvent *event) override;
    void hideEvent(QHideEvent *event) override;
private:
    using Command = std::function<void(const Client &)>;
    struct Reply {
        CalibrationState state;
        Preview preview;
        Preview livePreview;
        bool hasLivePreview = false;
        bool imageChanged = false;
        QString error;
    };
    CalibrationOptions options() const;
    void request(Command command = {});
    void display(const Reply &reply);
    void displayImage();
    void updateActions(bool available);
    void importFile();
    void exportFile();
    std::unique_ptr<Ui::CalibrationDialog> ui;
    Client client;
    QTimer poll;
    QFutureWatcher<Reply> watcher;
    QThreadPool rpcPool;
    CalibrationState state;
    Preview livePreview, samplePreview;
    int displayedView = -1;
    std::string displayedMode;
    Command queued;
    std::uint64_t revision = 0;
    bool busy = false, first = true;
};
}
