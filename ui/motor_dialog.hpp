#pragma once
#include <LumaSensor.hpp>
#include <QDialog>
#include <QFutureWatcher>
#include <QThreadPool>
#include <QTimer>
#include <functional>
#include <memory>
#include <vector>

namespace Ui { class MotorDialog; }

namespace luma {
class MotorDialog final : public QDialog {
public:
    explicit MotorDialog(Client client, QWidget *parent = nullptr);
    ~MotorDialog() override;

protected:
    void showEvent(QShowEvent *event) override;
    void hideEvent(QHideEvent *event) override;

private:
    using Command = std::function<void(const Client &)>;
    struct Reply {
        MotorState state;
        std::vector<SerialPortInfo> ports;
        bool hasPorts = false;
        bool closeOnSuccess = false;
        QString error;
    };

    Rs485MotorConfig readConfig() const;
    void request(Command command = {}, bool fetchPorts = false, bool closeOnSuccess = false);
    void populatePorts(const std::string &selectedPort);
    void display(const Reply &reply);
    void updateActions(bool available);

    std::unique_ptr<Ui::MotorDialog> ui;
    Client client;
    QTimer poll;
    QFutureWatcher<Reply> watcher;
    QThreadPool rpcPool;
    MotorState state;
    std::vector<SerialPortInfo> cachedPorts;
    Command queued;
    bool queuedFetchPorts = false;
    bool queuedCloseOnSuccess = false;
    bool busy = false;
    bool editing = false;
    bool loadedOnce = false;
};
}
